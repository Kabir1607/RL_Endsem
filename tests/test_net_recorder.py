"""Pure tests (no server) of the shared network, the style metrics, evaluation summaries and the recorder."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from vgc import config, encoder, style_metrics
from vgc.env import ACTION_SPACE, OBSERVATION_SPACE
from vgc.evaluate import EVAL_FIELDS, summarise
from vgc.net import PerishPolicy, make_extractor, policy_fn, ppo_policy_kwargs
from vgc.recorder import EPISODE_FIELDS, EVAL_ROW_FIELDS, RunRecorder


@pytest.fixture(scope="module")
def policy():
    torch.manual_seed(0)
    return PerishPolicy(OBSERVATION_SPACE, ACTION_SPACE, lambda _: 1e-4, **ppo_policy_kwargs())


def random_obs(rng):
    """An observation inside the declared space: embedding ids valid, other features in [0, 1]."""
    x = rng.random(encoder.OBS_LEN).astype(np.float32)
    chunks = encoder.chunks(x)
    from vgc import vgcbench
    s = vgcbench.EMBED_START
    chunks[:, s] = rng.integers(0, vgcbench.VOCAB_SIZES["abilities"], 12)
    chunks[:, s + 1] = rng.integers(0, vgcbench.VOCAB_SIZES["items"], 12)
    chunks[:, s + 2:s + 6] = rng.integers(0, vgcbench.VOCAB_SIZES["moves"], (12, 4))
    return x


def random_mask(rng):
    m = np.zeros((2, config.ACT_LEN), dtype=np.int8)
    m[0, rng.choice(27, rng.integers(1, 6), replace=False)] = 1
    m[1, rng.choice(27, rng.integers(1, 6), replace=False)] = 1
    return m.reshape(-1)


def test_policy_shapes(policy):
    proj = policy.pi_features_extractor.pokemon_proj
    assert proj.in_features == encoder.CHUNK_LEN + 6 * 31 and proj.out_features == config.NET_ARCH["d_model"]
    assert policy.action_net.out_features == 2 * config.ACT_LEN
    out = make_extractor()({"observation": torch.zeros(3, encoder.OBS_LEN), "action_mask": torch.zeros(3, 214)})
    assert out.shape == (3, config.NET_ARCH["d_model"])


def test_policy_actions_legal_and_predict_masked(policy):
    rng = np.random.default_rng(0)
    act = policy_fn(policy)
    for _ in range(100):
        obs = {"observation": random_obs(rng), "action_mask": random_mask(rng)}
        m = obs["action_mask"].reshape(2, -1)
        a = act(obs, obs["action_mask"])
        assert m[0, a[0]] and m[1, a[1]]
        batched = {k: v[None] for k, v in obs.items()}
        a2, _ = policy.predict(batched, deterministic=True)  # masked (VGC-Bench's original is not)
        assert (a2[0] == a).all()
        sampled, _ = policy.predict(batched, deterministic=False)
        assert m[0, sampled[0, 0]] and m[1, sampled[0, 1]]


def test_policy_deterministic(policy):
    """context.md test 9: same weights, same observation -> same greedy action."""
    rng = np.random.default_rng(1)
    obs = {"observation": random_obs(rng), "action_mask": random_mask(rng)}
    act = policy_fn(policy)
    assert all((act(obs, obs["action_mask"]) == act(obs, obs["action_mask"])).all() for _ in range(5))


def _battle(outcome, used=0, uses=0, pwin=0, seq=0, team="A08", steps=10, fb=0, opp="bc"):
    return dict(outcome=outcome, opponent=opp, perish_song_used=used, perish_song_uses=uses, perish_win=pwin,
                seq_completed=seq, opp_team=team, len_steps=steps, len_turns=steps - 2, fallback_count=fb,
                truncated=False, perish_faints=pwin, disc_shaping_sum=0.0, ep_return_shaped=0.5)


def test_style_metrics():
    b = [_battle(1, 1, 2, 1, 1), _battle(1), _battle(-1, 1, 1), _battle(0)]
    assert style_metrics.perish_use_rate(b) == 0.5
    assert style_metrics.perish_win_share(b) == 0.5
    assert style_metrics.seq_completion_rate(b) == pytest.approx(1 / 3)
    assert np.isnan(style_metrics.seq_completion_rate([_battle(1)]))
    assert style_metrics.discovery_step([0, 10, 20, 30], [0.6, 0.2, 0.5, 0.7]) == 20
    assert np.isnan(style_metrics.discovery_step([0, 10], [0.9, 0.1]))


def test_summarise_stratified_and_columns():
    teams = config.EVAL_TEAMS["A"]
    b = [_battle(1, team="A08"), _battle(-1, team="A09"), _battle(1, team="A10", fb=2)]
    s = summarise(b, teams, opponents=("bc",))
    assert set(EVAL_FIELDS) <= set(s) and len(s["cells"]) == 3
    assert s["wins"] == 2 and s["wr_08"] == 1 and s["wr_09"] == 0 and s["fallback_rate"] == 2 / 30
    with pytest.raises(RuntimeError):
        summarise(b[:2], teams, opponents=("bc",))  # A10 missing: not stratified
    with pytest.raises(RuntimeError):
        summarise(b, teams, opponents=("bc", "bcsp20"))  # no bcsp20 battles: not stratified over agents


def test_recorder_files(tmp_path):
    rec = RunRecorder("test", "A", "baseline", 0, eval_env=False, runs_dir=tmp_path)
    cfg = rec.write_run_config({"lr": 1e-4})
    assert cfg["config"]["GAMMA"] == config.GAMMA and cfg["git"]["commit"]
    for i in range(3):
        rec.episode_end(10 * (i + 1), _battle(1 if i else -1, used=1))
    b = [_battle(1, team=t) for t in config.EVAL_TEAMS["A"]]
    rec.record_eval(0, summarise(b, config.EVAL_TEAMS["A"], opponents=("bc",)))
    rec.record_eval(30, summarise(b, config.EVAL_TEAMS["A"], opponents=("bc",)))
    rec.log_scalars(30, {"loss": 0.5})
    rec.close()
    d = rec.dir
    ev = pd.read_csv(d / "eval.csv")
    assert list(ev.columns) == EVAL_ROW_FIELDS and list(ev["step"]) == [0, 30]
    ep = pd.read_csv(d / "train_episodes.csv")
    assert list(ep.columns) == EPISODE_FIELDS and list(ep["battle_idx"]) == [1, 2, 3]
    assert (d / "learning_curve.png").exists() and (d / "ckpt").is_dir()
    assert len(pd.read_csv(d / "eval_cells.csv")) == 6
    assert json.loads((d / "run_config.json").read_text())["run_id"] == "test_A_baseline_s0"
    with pytest.raises(FileExistsError):
        RunRecorder("test", "A", "baseline", 0, eval_env=False, runs_dir=tmp_path)
