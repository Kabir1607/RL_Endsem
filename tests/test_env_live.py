"""Live tests of the shared env (context.md Section 11, items 2-5): need a Showdown server (see conftest).

The scripted policy below: turn 1 Gengar sings and Gothitelle protects; afterwards each slot plays a
random legal non-switch action when it has one. This makes perish counters appear in most battles.
"""

import numpy as np
import pytest
from poke_env.data.normalize import to_id_str

from vgc import actions, config, encoder, mechanics, vgcbench
from vgc.env import make_env

N_BATTLES = 8


def scripted(env, rng):
    def policy(obs, mask):
        battle = env.get_wrapper_attr("battle")
        mask2 = actions.split(mask)
        picks = []
        for slot in range(2):
            legal = mask2[slot] if slot == 0 else actions.slot2_mask(mask2, picks[0])
            mon = battle.active_pokemon[slot]
            choice = None
            if mon is not None and battle.turn == 1 and not any(battle.force_switch):
                wanted = {"gengar": "perishsong", "gothitelle": "protect"}.get(to_id_str(mon.species))
                moves = list(mon.moves)[:4]
                if wanted in moves and legal[actions.move_action(moves.index(wanted), 0)]:
                    choice = actions.move_action(moves.index(wanted), 0)
            if choice is None:
                options = [a for a in np.flatnonzero(legal) if a >= 7] or list(np.flatnonzero(legal))
                choice = int(rng.choice(options))
            picks.append(choice)
        return np.array(picks, dtype=np.int64)
    return policy


def check_obs(obs, battle):
    x = obs["observation"]
    assert x.shape == (encoder.OBS_LEN,) and x.dtype == np.float32
    assert np.isfinite(x).all()
    assert encoder.OBSERVATION_SPACE.contains(x)
    chunks = encoder.chunks(x)
    extras = chunks[:, encoder.EXTRA_SLICE]
    assert (extras >= 0).all() and (extras <= 1).all()
    # Our rows: chunk i is battle.team[i]; check perish one-hot, trapped flag and active slot.
    for side, team, opp in ((0, battle.team, False), (1, battle.opponent_team, True)):
        for i, mon in enumerate(team.values()):
            row = chunks[side * 6 + i, encoder.EXTRA_SLICE]
            k = mechanics.perish_count(mon)
            assert row[{None: 0, 3: 1, 2: 2, 1: 3, 0: 3}[k]] == 1 and row[:4].sum() == 1, (mon.species, k, row[:4])
            assert row[4] == float(mechanics.is_trapped(mon, battle, opponent=opp))
            assert row[6:9].sum() == 1


def run_battles(env, n, rng):
    ends, counts = [], []
    policy = scripted(env, rng)
    for _ in range(n):
        obs, _ = env.reset()
        battle = env.get_wrapper_attr("battle")
        # team preview: all 4 brought, file order; our leads are Gothitelle + Gengar
        assert [to_id_str(m.species) for m in battle.active_pokemon] == ["gothitelle", "gengar"]
        assert all(m.selected_in_teampreview for m in battle.team.values())
        seq = {}
        done = False
        while not done:
            check_obs(obs, battle)
            for mon in battle.opponent_active_pokemon:
                k = mechanics.perish_count(mon)
                if mon is not None and k is not None:
                    seq.setdefault(to_id_str(mon.species), []).append(k)
            obs, reward, terminated, truncated, info = env.step(policy(obs, env.get_wrapper_attr("action_masks")()))
            done = terminated or truncated
            if not done:
                assert abs(reward) <= 2
        end = info["battle_end"]
        assert not end["truncated"]
        # terminal step carries the outcome; the discounted shaping sum telescopes to 0
        assert abs(end["disc_shaping_sum"]) < 1e-6
        assert end["max_abs_shaping"] <= 2
        assert end["outcome"] == (1 if battle.won else (-1 if battle.lost else 0))
        ends.append(end)
        counts.append(seq)
    return ends, counts


@pytest.mark.parametrize("env_name,reward", [("A", "baseline"), ("B", "perish")])
def test_train_env(showdown, env_name, reward):
    env = make_env(env_name, "train", seed=0, reward=reward, arm=f"t{reward[0]}")
    rng = np.random.default_rng(0)
    ends, counts = run_battles(env, N_BATTLES, rng)
    for _ in range(2):  # Gengar can be knocked out or flinched before singing; play on until a song lands
        if any(e["perish_song_used"] for e in ends):
            break
        more_ends, more_counts = run_battles(env, N_BATTLES, rng)
        ends, counts = ends + more_ends, counts + more_counts
    assert {e["opp_team"] for e in ends} <= set(config.TRAIN_TEAMS[env_name])
    # Perish counters start at 3 and only ever drop by 1 (at each end of turn) while the Pokemon stays in.
    # Requests are not one per turn: a forced switch after a faint comes after that turn's tick.
    for seq in counts:
        for ks in seq.values():
            changes = [k for i, k in enumerate(ks) if i == 0 or k != ks[i - 1]]
            assert changes[0] == 3, ks
            # each change is a drop of 1, or a reset to 3 (the random moves after turn 1 can sing again)
            assert all(b == a - 1 or b == 3 for a, b in zip(changes, changes[1:])), ks
    assert any(e["perish_song_used"] for e in ends)
    env.close()


def test_eval_env_stratified(showdown):
    env = make_env("A", "eval", seed=0, role="eval", n_per_team=2, opponent="heuristic", monitor=False, arm="tev")
    ends, _ = run_battles(env, 6, np.random.default_rng(1))
    assert [e["opp_team"] for e in ends] == ["A08", "A08", "A09", "A09", "A10", "A10"]
    env.close()


def test_pool_env_swaps_agents(showdown):
    """With a pool, each battle's opponent agent is the one the builder scheduled, and it really plays."""
    pool = ("bc", "heuristic", "maxbp")
    env = make_env("A", "eval", seed=0, role="eval", n_per_team=3, opponent=pool, monitor=False, arm="tpool")
    ends, _ = run_battles(env, 9, np.random.default_rng(3))
    assert [(e["opp_team"], e["opponent"]) for e in ends] == [(t, o) for t in ("A08", "A09", "A10") for o in pool]
    players = env.get_wrapper_attr("players")
    assert set(players) == set(pool) and env.get_wrapper_attr("opponent") is players["maxbp"]
    env.close()


def test_policy_opponent_env(showdown):
    env = make_env("B", "train", seed=1, opponent="bc", arm="tbc")
    ends, _ = run_battles(env, 3, np.random.default_rng(2))
    assert len(ends) == 3
    env.close()


def test_raw_obs_matches_vgcbench(showdown):
    """Our additions are appended; the first CHUNK_LEN floats of each chunk are VGC-Bench's own."""
    env = make_env("A", "train", seed=2, monitor=False, arm="traw")
    obs, _ = env.reset()
    base = vgcbench.embed_battle(env.battle, fake_rating=2000).reshape(12, vgcbench.CHUNK_LEN)
    np.testing.assert_array_equal(encoder.chunks(obs["observation"])[:, :vgcbench.CHUNK_LEN], base)
    env.close()


def test_perish_potential_k_over_4(showdown):
    """The perish-aware potential counts a trapped Pokemon with perish count k as k/4 alive (reward.py), and
    is otherwise the baseline: Phi_perish - Phi_baseline = 0.5/N * (sum_ours (l-1) - sum_theirs (l-1))."""
    from vgc import reward, teamsheet
    env = make_env("A", "train", seed=4, reward="perish", opponent="heuristic", arm="tpot")
    policy = scripted(env, np.random.default_rng(4))
    gaps = []
    for _ in range(N_BATTLES):
        obs, _ = env.reset()
        done = False
        while not done:
            battle = env.get_wrapper_attr("battle")
            tid = env.get_wrapper_attr("team_id")
            diff = reward.potential(battle, tid, "perish") - reward.potential(battle, tid, "baseline")
            expected = 0.0
            for mons, opp, sign in ((teamsheet.our_mons(battle), False, 1), (teamsheet.opp_mons(battle, tid), True, -1)):
                for m in mons:
                    k = mechanics.perish_count(m)
                    if m is not None and not m.fainted and k is not None and mechanics.is_trapped(m, battle, opponent=opp):
                        expected += sign * (k / 4 - 1)
            assert diff == pytest.approx(0.5 * expected / config.N_TEAM, abs=1e-12)
            gaps.append(diff)
            obs, _, terminated, truncated, info = env.step(policy(obs, env.get_wrapper_attr("action_masks")()))
            done = terminated or truncated
        assert abs(info["battle_end"]["disc_shaping_sum"]) < 1e-6
    assert max(gaps) > 0  # the song landed on trapped opponents at least once: perish-aware Phi jumped
    env.close()
