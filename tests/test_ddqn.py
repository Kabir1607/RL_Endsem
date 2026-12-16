"""Pure tests of the DDQN arm (context.md test 7; docs/DDQN_PLAN.md Section 9). No server needed."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from vgc import actions, config, encoder
from vgc.ddqn.agent import (DDQNAgent, DDQNSettings, greedy_joint_torch, masked_argmax, select_actions,
                            slot2_mask_torch)
from vgc.ddqn.model import BranchingDuelingQ
from vgc.ddqn.policy import load_policy, save_checkpoint
from vgc.ddqn.replay import PrioritizedReplay, SumMinTree, UniformReplay

G = config.GAMMA


def random_mask(rng, forced=False):
    m = np.zeros((2, config.ACT_LEN), dtype=bool)
    if forced:  # both slots must switch, one bench Pokemon: switch or pass each
        m[:, [3, 0]] = True
        return m
    for d in range(2):
        m[d, rng.choice(27, rng.integers(1, 8), replace=False)] = True
    return m


def random_obs(rng, n=1):
    x = rng.random((n, encoder.OBS_LEN)).astype(np.float32)
    from vgc import vgcbench
    c = encoder.chunks(x)
    c[..., vgcbench.EMBED_START:vgcbench.EMBED_START + 6] = rng.integers(0, 300, c[..., :6].shape)
    return x


# ---------- 1. masked selection never illegal (acting and targets), slot 2 conditioned ----------


def test_select_actions_legal_and_conditioned():
    rng = np.random.default_rng(0)
    for i in range(3000):
        m = random_mask(rng, forced=(i % 10 == 0))
        q = rng.normal(size=(2, config.ACT_LEN))
        q[~m] = 1e9  # illegal actions look best: must never be picked
        a = select_actions(q, m.reshape(-1), epsilon=[0.0, 1.0][i % 2], rng=rng)
        assert m[0, a[0]] and m[1, a[1]]
        legal2 = actions.slot2_mask(m, a[0])
        if legal2.any():
            assert legal2[a[1]]  # jointly legal: the env's fallback never needs to fire
        _, fired = actions.resolve_joint(a, m.reshape(-1))
        assert not fired or not legal2.any()


def test_masked_argmax_ties_and_empty():
    legal = np.array([False, True, True, False])
    assert masked_argmax(np.array([9.0, 1.0, 1.0, 9.0]), legal) == 1
    with pytest.raises(ValueError):
        masked_argmax(np.zeros(4), np.zeros(4, dtype=bool))


def test_slot2_mask_torch_matches_numpy():
    rng = np.random.default_rng(1)
    masks, a1s = [], []
    for i in range(500):
        m = random_mask(rng, forced=(i % 7 == 0))
        m[0, 0] = m[0, 0] or i % 5 == 0  # include voluntary passes
        masks.append(m)
        a1s.append(rng.choice(np.flatnonzero(m[0])))
    t = slot2_mask_torch(torch.as_tensor(np.stack(masks)), torch.as_tensor(np.array(a1s)))
    for m, a1, row in zip(masks, a1s, t.numpy()):
        expected = actions.slot2_mask(m, a1)
        if not expected.any():
            expected = m[1]
        np.testing.assert_array_equal(row, expected)


def test_greedy_joint_torch_legal():
    rng = np.random.default_rng(2)
    m = torch.as_tensor(np.stack([random_mask(rng) for _ in range(256)]))
    q = torch.randn(256, 2, config.ACT_LEN)
    q[~m] = 1e9
    a = greedy_joint_torch(q, m)
    assert m[torch.arange(256), 0, a[:, 0]].all() and m[torch.arange(256), 1, a[:, 1]].all()


# ---------- 2. dueling mean over legal actions only ----------


def test_dueling_mean_over_legal_actions():
    torch.manual_seed(0)
    rng = np.random.default_rng(3)
    model = BranchingDuelingQ()
    obs = torch.as_tensor(random_obs(rng, 4))
    m = torch.as_tensor(np.stack([random_mask(rng) for _ in range(4)]))
    q = model(obs, m)
    v = model.value(model.torso({"observation": obs}))
    for d in range(2):  # mean over legal Q_d equals V: illegal advantages do not enter
        legal_mean = (q[:, d] * m[:, d]).sum(1) / m[:, d].sum(1)
        torch.testing.assert_close(legal_mean, v.squeeze(1), atol=1e-5, rtol=1e-5)


# ---------- 3. n-step returns by hand ----------


def small_replay(cls=UniformReplay, capacity=50, **kw):
    return cls(capacity, n_step=3, gamma=G, rng=np.random.default_rng(0), obs_len=4, obs_dtype="float32", **kw)


def legal_mask():
    m = np.zeros((2, config.ACT_LEN), dtype=bool)
    m[:, 7] = True
    return m


def play(replay, rewards, end, first_obs=0.0, perish=None):
    """Feed one battle of len(rewards) steps; end in {"terminated", "truncated"}. Obs t = first_obs + t."""
    m = legal_mask()
    for t, r in enumerate(rewards):
        last = t == len(rewards) - 1
        replay.add(np.full(4, first_obs + t), m, [7, 7], r, np.full(4, first_obs + t + 1), m,
                   terminated=last and end == "terminated", truncated=last and end == "truncated",
                   perish=bool(perish[t]) if perish is not None else False)


def test_nstep_terminated_battle():
    rb = small_replay()
    r = [1.0, 2.0, 3.0, 4.0, 5.0]
    play(rb, r, "terminated")
    assert len(rb) == 5
    b = rb.batch(np.arange(5))
    exp = [r[0] + G * r[1] + G**2 * r[2], r[1] + G * r[2] + G**2 * r[3], r[2] + G * r[3] + G**2 * r[4],
           r[3] + G * r[4], r[4]]
    np.testing.assert_allclose(b["returns"], exp, rtol=1e-6)
    np.testing.assert_allclose(b["discounts"], [G**3, G**3, G**3, G**2, G], rtol=1e-6)
    np.testing.assert_array_equal(b["terminated"], [False, False, True, True, True])
    np.testing.assert_array_equal(b["obs"][:, 0], [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(b["next_obs"][:2, 0], [3, 4])  # s_{t+3}
    assert not b["next_mask"][2:].any() and not b["next_obs"][2:].any()  # no bootstrap after termination


def test_nstep_truncated_battle_bootstraps_from_final_state():
    rb = small_replay()
    play(rb, [1.0, 1.0, 1.0, 1.0], "truncated")
    b = rb.batch(np.arange(4))
    assert not b["terminated"].any()
    np.testing.assert_array_equal(b["next_obs"][:, 0], [3, 4, 4, 4])  # s_3, then the stored final s_4
    np.testing.assert_allclose(b["discounts"], [G**3, G**3, G**2, G], rtol=1e-6)


def test_nstep_no_leak_across_battles_and_perish_tag():
    rb = small_replay()
    play(rb, [1.0, 1.0], "terminated", first_obs=0, perish=[1, 0])
    play(rb, [10.0, 10.0, 10.0, 10.0], "terminated", first_obs=100)
    b = rb.batch(np.arange(len(rb)))
    np.testing.assert_allclose(b["returns"][:2], [1 + G, 1])  # nothing of battle 2 leaks into battle 1
    np.testing.assert_array_equal(b["obs"][:, 0], [0, 1, 100, 101, 102, 103])
    np.testing.assert_array_equal(b["perish"], [True, False, False, False, False, False])
    assert rb.rows == 2 + 4  # one row per state; terminated battles store no final state
    assert b["next_obs"][2, 0] == 103 and b["terminated"][3:].all()  # battle 2, t=0 bootstraps from its s_3


def test_replay_refuses_overflow():
    rb = small_replay(capacity=3)
    with pytest.raises(OverflowError):
        play(rb, [1.0] * 5, "terminated")


# ---------- 4. Double-DQN targets by hand ----------


def test_double_q_targets():
    torch.manual_seed(0)
    rng = np.random.default_rng(4)
    s = replace(DDQNSettings(), batch_size=4)
    agent = DDQNAgent(s, torch.device("cpu"), rng)
    with torch.no_grad():  # make the target differ from the online net
        for p in agent.target.parameters():
            p.add_(0.05 * torch.randn_like(p))
    nmask = np.stack([random_mask(rng) for _ in range(4)])
    batch = dict(idx=np.arange(4), obs=random_obs(rng, 4), mask=nmask.copy(), actions=np.tile([[7, 7]], (4, 1)),
                 returns=np.array([0.5, -1.0, 0.2, 0.0], np.float32),
                 discounts=np.array([G**3, G**3, G, G**2], np.float32),
                 terminated=np.array([False, True, False, False]), next_obs=random_obs(rng, 4), next_mask=nmask,
                 perish=np.zeros(4, bool), weights=np.ones(4, np.float32))
    b = agent.to_torch(batch)
    y = agent.targets(b).numpy()
    for i in range(4):
        if batch["terminated"][i]:
            assert y[i] == pytest.approx(batch["returns"][i])
            continue
        o = torch.as_tensor(batch["next_obs"][i:i + 1])
        m = torch.as_tensor(nmask[i:i + 1])
        with torch.no_grad():
            q_on = agent.online(o, m)[0].numpy()
            q_tg = agent.target(o, m)[0].numpy()
        a = select_actions(q_on, nmask[i], 0.0, rng)  # online picks, target evaluates
        expected = batch["returns"][i] + batch["discounts"][i] * 0.5 * (q_tg[0, a[0]] + q_tg[1, a[1]])
        assert y[i] == pytest.approx(expected, rel=1e-4, abs=1e-5)


def test_update_learns_a_fixed_batch():
    torch.manual_seed(0)
    rng = np.random.default_rng(5)
    agent = DDQNAgent(replace(DDQNSettings(), lr=1e-3), torch.device("cpu"), rng)
    rb = small_replay(capacity=40)
    rb = UniformReplay(40, n_step=3, gamma=G, rng=np.random.default_rng(0))  # real observation length
    m = legal_mask()
    obs = random_obs(rng, 9)
    for t in range(8):
        rb.add(obs[t], m, [7, 7], 1.0, obs[t + 1], m, terminated=t == 7, truncated=False)
    batch = rb.batch(np.arange(8))
    agent.update(batch)
    first = agent.diagnostics()
    for _ in range(60):
        td = agent.update(batch, need_td=True)
    last = agent.diagnostics()
    assert last["loss"] < first["loss"] and tuple(td.shape) == (8,)


def test_nonfinite_update_is_reported():
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    agent = DDQNAgent(DDQNSettings(), torch.device("cpu"), rng)
    rb = UniformReplay(40, n_step=3, gamma=G, rng=np.random.default_rng(0))
    m = legal_mask()
    obs = random_obs(rng, 5)
    for t in range(4):
        rb.add(obs[t], m, [7, 7], 1.0, obs[t + 1], m, terminated=t == 3, truncated=False)
    batch = rb.batch(np.arange(4))
    batch["returns"][0] = np.nan
    agent.update(batch)
    with pytest.raises(FloatingPointError):
        agent.diagnostics()


# ---------- 5. prioritised replay ----------


def test_sum_min_tree():
    t = SumMinTree(5)
    t.update([0, 1, 2, 3, 4], [1.0, 2.0, 3.0, 4.0, 5.0])
    assert t.total == 15 and t.min == 1
    t.update([2, 2], [10.0, 0.5])  # last write wins
    assert t.total == pytest.approx(12.5) and t.min == 0.5
    np.testing.assert_array_equal(t.find([0.0, 0.99, 1.0, 2.99, 3.0, 3.49, 3.5, 12.49]), [0, 0, 1, 1, 2, 2, 3, 4])
    with pytest.raises(ValueError):
        t.update([0], [0.0])


def test_per_sampling_matches_priorities():
    rb = small_replay(PrioritizedReplay, capacity=20, alpha=1.0, eps=0.0)
    play(rb, [0.0] * 10, "terminated")
    assert np.allclose(rb.tree.leaf(np.arange(10)), 1.0)  # new transitions at max priority
    pri = np.arange(1, 11, dtype=float)
    rb.update_priorities(np.arange(10), pri)  # alpha 1, eps 0: priority = |td|
    counts = np.zeros(10)
    for _ in range(2000):
        counts += np.bincount(rb.sample(10, beta=0.4)["idx"], minlength=10)
    freq = counts / counts.sum()
    np.testing.assert_allclose(freq, pri / pri.sum(), atol=0.01)


def test_per_importance_weights():
    rb = small_replay(PrioritizedReplay, capacity=20, alpha=0.6, eps=1e-6)
    play(rb, [0.0] * 6, "terminated")
    td = np.array([0.1, 0.5, 1.0, 2.0, 0.01, 3.0])
    rb.update_priorities(np.arange(6), td)
    p = (td + 1e-6) ** 0.6
    b = rb.sample(6, beta=0.7)
    probs = p[b["idx"]] / p.sum()
    w = (6 * probs) ** -0.7
    np.testing.assert_allclose(b["weights"], w / w.max(), rtol=1e-5)  # normalised by the batch maximum
    assert b["weights"].max() == pytest.approx(1.0)
    assert rb.max_priority == pytest.approx(p.max())


def test_schedules():
    s = DDQNSettings()
    assert s.epsilon(0) == 1.0 and s.epsilon(int(0.25 * s.total_steps)) == pytest.approx(0.05)
    assert s.epsilon(s.total_steps) == pytest.approx(0.05)
    assert s.beta(0) == pytest.approx(0.4) and s.beta(s.total_steps) == pytest.approx(1.0)


# ---------- 7. checkpoint round trip, determinism ----------


def test_checkpoint_roundtrip_and_determinism(tmp_path):
    torch.manual_seed(0)
    rng = np.random.default_rng(6)
    agent = DDQNAgent(DDQNSettings(), torch.device("cpu"), rng)
    path = save_checkpoint(tmp_path / "step_10", agent, np.int64(10), {"seed": np.int64(0)})
    policy = load_policy(path)
    for _ in range(5):
        obs, m = random_obs(rng)[0], random_mask(rng)
        a = agent.greedy({"observation": obs}, m.reshape(-1))
        assert (policy({"observation": obs}, m.reshape(-1)) == a).all()
        assert (agent.greedy({"observation": obs}, m.reshape(-1)) == a).all()


def test_per_weights_not_crushed_by_one_tiny_priority():
    """The reason for batch-max normalisation: one near-zero priority must not shrink every other weight."""
    rb = small_replay(PrioritizedReplay, capacity=200, alpha=0.6, eps=1e-6)
    play(rb, [0.0] * 100, "terminated")
    td = np.full(100, 0.5)
    td[0] = 0.0  # priority (1e-6)^0.6
    rb.update_priorities(np.arange(100), td)
    b = rb.sample(32, beta=0.4)
    assert 0 not in b["idx"] or b["weights"].max() == pytest.approx(1.0)
    assert b["weights"].mean() > 0.5
