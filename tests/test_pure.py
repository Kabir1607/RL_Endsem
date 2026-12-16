"""Tests that need no server: config, team files, action helpers, joint legality, log parsing, encoder sizes."""

from types import SimpleNamespace

import numpy as np
import pytest

from vgc import actions, config, encoder, mechanics, teamsheet, vgcbench


def test_team_splits():
    for env in config.ENVS:
        assert len(config.TRAIN_TEAMS[env]) == 7 and len(config.EVAL_TEAMS[env]) == 3
        assert not set(config.TRAIN_TEAMS[env]) & set(config.EVAL_TEAMS[env])
        assert all(t.startswith(env) for t in config.ENV_TEAM_FILES[env])
    assert len(config.TEAM_PATHS) == 20


def test_our_team_order():
    assert teamsheet.OUR_SPECIES == ("gothitelle", "gengar", "incineroar", "amoonguss")
    goth = teamsheet.OUR_SHEETS[0]
    assert goth.ability == "shadowtag" and goth.level == 50
    assert "perishsong" in teamsheet.OUR_SHEETS[1].moves


def test_account_names_fit_and_never_repeat():
    for role in config.ROLE_ABBREV:
        assert len(config.account_name("abcdefghij", role)) <= config.MAX_USERNAME_LEN
    with pytest.raises(AssertionError):
        config.account_name("abcdefghijk", "agent")
    names = [config.account_name("dup", "opp") for _ in range(50)]  # the ladder's old hang: same name twice
    assert len(set(names)) == 50 and all(len(n) <= config.MAX_USERNAME_LEN for n in names)


def test_encoder_sizes():
    assert vgcbench.CHUNK_LEN == 578
    assert encoder.CHUNK_LEN == vgcbench.CHUNK_LEN + encoder.EXTRA_LEN
    assert encoder.OBS_LEN == 12 * encoder.CHUNK_LEN


def test_move_action_roundtrip():
    for m in range(4):
        for t in range(-2, 3):
            a = actions.move_action(m, t)
            assert actions.is_move(a) and actions.move_index(a) == m and actions.move_target(a) == t
    assert actions.move_action(0, 0) == 9  # e.g. Perish Song (no target) as Gengar's first move


def _mask(slot1, slot2):
    m = np.zeros((2, config.ACT_LEN), dtype=np.int8)
    m[0, slot1] = 1
    m[1, slot2] = 1
    return m.reshape(-1)


def test_joint_double_switch_resolved():
    mask = _mask([3, 4, 10], [3, 4, 20])
    a, fired = actions.resolve_joint([3, 3], mask)
    assert fired and a[1] == 20  # first legal move replaces the duplicate switch
    a, fired = actions.resolve_joint([3, 4], mask)
    assert not fired and list(a) == [3, 4]


def test_joint_voluntary_double_pass_resolved():
    mask = _mask([0, 10], [0, 3])
    a, fired = actions.resolve_joint([0, 0], mask)
    assert fired and a[1] == 3


def test_joint_forced_pass_allowed():
    # Forced switch with one bench Pokemon left: slot 1 switches, slot 2 must pass.
    mask = _mask([3, 0], [3, 0])
    a, fired = actions.resolve_joint([3, 3], mask)
    assert fired and a[1] == 0


def test_per_slot_illegal_rejected():
    with pytest.raises(ValueError):
        actions.resolve_joint([5, 3], _mask([3], [3]))


def test_random_legal_is_jointly_legal():
    rng = np.random.default_rng(0)
    mask = _mask([0, 3, 4, 10, 11], [0, 3, 4, 20])
    for _ in range(200):
        a = actions.random_legal(mask, rng)
        _, fired = actions.resolve_joint(a, mask)
        assert not fired


def _log(lines, role="p1"):
    return SimpleNamespace(player_role=role, _replay_data=[l.split("|") for l in lines])


def test_perish_log_completed_sequence():
    battle = _log([
        "|turn|1",
        "|move|p1b: Gengar|Perish Song|p1b: Gengar",
        "|-start|p1a: Gothitelle|perish3|[silent]",
        "|-start|p1b: Gengar|perish3|[silent]",
        "|-start|p2a: Hatterene|perish3|[silent]",
        "|-start|p2b: Torkoal|perish3|[silent]",
        "|-start|p1a: Gothitelle|perish3",
        "|turn|2",
        "|-start|p1a: Gothitelle|perish2",
        "|turn|3",
        "|switch|p1a: Incineroar|Incineroar, L50|202/202",
        "|switch|p1b: Amoonguss|Amoonguss, L50|219/219",
        "|-start|p2a: Hatterene|perish0",
        "|-start|p2b: Torkoal|perish0",
        "|faint|p2a: Hatterene",
        "|faint|p2b: Torkoal",
    ])
    log = mechanics.parse_perish_log(battle)
    assert log.song_uses == 1 and log.opp_perish_faints == 2 and log.our_perish_faints == 0
    assert log.completed_sequences() == 1


def test_perish_log_own_perish_faint_not_completed():
    battle = _log([
        "|turn|1",
        "|move|p1b: Gengar|Perish Song|p1b: Gengar",
        "|-start|p1a: Gothitelle|perish3|[silent]",
        "|-start|p2a: Hatterene|perish3|[silent]",
        "|turn|4",
        "|-start|p1a: Gothitelle|perish0",
        "|-start|p2a: Hatterene|perish0",
        "|faint|p1a: Gothitelle",
        "|faint|p2a: Hatterene",
    ])
    log = mechanics.parse_perish_log(battle)
    assert log.opp_perish_faints == 1 and log.our_perish_faints == 1 and log.completed_sequences() == 0


def test_attack_faint_is_not_perish_faint():
    battle = _log(["|turn|1", "|move|p2a: Hatterene|Psychic|p1b: Gengar", "|faint|p1b: Gengar"])
    log = mechanics.parse_perish_log(battle)
    assert log.our_perish_faints == 0 and log.opp_perish_faints == 0


def test_parse_pool():
    from vgc.teams import parse_pool, pool_label
    assert parse_pool("bc") == (("bc", 1.0),)
    assert parse_pool(("bc", "bcsp20")) == (("bc", 0.5), ("bcsp20", 0.5))
    assert parse_pool({"bc": 3, "bcsp20": 1}) == (("bc", 0.75), ("bcsp20", 0.25))
    assert pool_label(("bc", "bcsp20", "bcsp100")) == "bc+bcsp20+bcsp100"
    for bad in ((), ("bc", "bc"), {"bc": 0}):
        with pytest.raises(ValueError):
            parse_pool(bad)


def test_builders_with_pool():
    from vgc.teams import RandomOpponentTeambuilder, StratifiedOpponentTeambuilder
    pool = ("bc", "bcsp20", "bcsp100")
    st = StratifiedOpponentTeambuilder(config.EVAL_TEAMS["A"], 3, pool=pool)
    for _ in range(9):
        st.yield_team()
    assert list(zip(st.sent, st.sent_opp)) == [(t, o) for t in config.EVAL_TEAMS["A"] for o in pool]
    with pytest.raises(ValueError):
        st.restart(2)  # 2 per team cannot cover 3 agents
    # team sequence of a seed does not depend on the pool; agents are drawn by weight
    a = RandomOpponentTeambuilder("A", 7, pool="bc")
    b = RandomOpponentTeambuilder("A", 7, pool={"bc": 0.9, "bcsp20": 0.1})
    for _ in range(2000):
        a.yield_team()
        b.yield_team()
    assert a.sent == b.sent and set(a.sent) <= set(config.TRAIN_TEAMS["A"])
    share = b.sent_opp.count("bc") / len(b.sent_opp)
    assert 0.87 < share < 0.93


def test_attack_rule_fallback_never_protects():
    """Gothitelle with Psychic disabled (Cursed Body): legal Protect, Helping Hand, Trick Room only."""
    from types import SimpleNamespace
    from poke_env.battle import Move
    from vgc import pilots
    moves = {m: Move(m, gen=9) for m in ("psychic", "protect", "helpinghand", "trickroom")}
    mon = SimpleNamespace(moves=moves, species="gothitelle")
    legal = np.zeros(config.ACT_LEN, dtype=bool)
    legal[[actions.move_action(1, 0), actions.move_action(2, -2), actions.move_action(3, 0)]] = True
    a = pilots._no_damage_fallback(mon, legal)
    assert pilots._move_at(mon, a).id == "helpinghand"
    only_protect = np.zeros(config.ACT_LEN, dtype=bool)
    only_protect[[actions.move_action(1, 0), 3]] = True  # Protect or a switch
    assert pilots._no_damage_fallback(mon, only_protect) == 3


def test_battle_log_html_and_digest():
    from vgc import battle_logs
    text = ("\n".join([">battle-x-1", "|player|p1|us|1|", "|player|p2|them|2|", "|turn|1",
                        "|move|p1b: Gengar|Perish Song|p1b: Gengar", "|-start|p2a: Hatterene|perish3|[silent]",
                        "|faint|p2a: Hatterene", "|uhtml|otsrequest|<button>", "|win|us"]) + "\n")
    page = battle_logs.to_html(text + "|raw|</script><script>alert(1)\n")
    assert "<title>battle-x-1</title>" in page and "|move|p1b: Gengar|Perish Song" in page
    assert "</script><script>alert" not in page  # the log cannot close the script block
    d = battle_logs.digest(text)
    assert "=== Turn 1 ===" in d and "Gengar uses Perish Song" in d and "faints" in d and "us wins" in d
    assert battle_logs.players(text) == ("us", "them")
