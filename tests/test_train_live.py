"""Live end-to-end tests: evaluation with a policy and with a pilot, and a tiny PPO run through the
recorder and callbacks (needs a Showdown server; see conftest)."""

import numpy as np
import pandas as pd
import pytest
import torch
from stable_baselines3 import PPO

from vgc import actions, config, net
from vgc.callbacks import EvalCurveCallback, TrainEpisodeLogger, greedy_policy_fn
from vgc.env import make_env
from vgc.evaluate import EVAL_FIELDS, evaluate, make_eval_env
from vgc.pilots import AttackPilot
from vgc.recorder import RunRecorder, seed_everything


def test_evaluate_random_and_pilot(showdown):
    env = make_eval_env("A", seed=0, arm="tevl")  # default: config.EVAL_OPPONENTS (pool + held-out agent)
    rng = np.random.default_rng(0)
    s = evaluate(lambda obs, mask: actions.random_legal(mask, rng), env=env, n=12)
    assert set(EVAL_FIELDS) <= set(s) and s["eval_n"] == 12
    assert len(s["cells"]) == 12 and all(c["battles"] == 1 for c in s["cells"])
    s = evaluate(AttackPilot().as_policy(env), env=env, n=12, return_battles=True)
    assert s["perish_use_rate"] == 0  # the attack pilot never sings
    pool = list(config.EVAL_OPPONENTS)
    assert sum(b["opponent"] in config.HELDOUT_OPPONENTS for b in s["battles"]) == 3  # one per held-out team
    assert [(b["opp_team"], b["opponent"]) for b in s["battles"]] == [(t, o) for t in ("A08", "A09", "A10") for o in pool]
    with pytest.raises(ValueError):
        evaluate(AttackPilot().as_policy(env), env=env, n=9)  # 9 battles cannot cover 3 teams x 4 agents
    env.close()


def test_ppo_smoke_run(showdown, tmp_path):
    seed_everything(0)
    env = make_env("A", "train", seed=0, arm="tppo")
    rec = RunRecorder("tppo", "A", "baseline", 0, runs_dir=tmp_path, n_eval=12)
    model = PPO(net.PerishPolicy, env, n_steps=32, batch_size=16, n_epochs=1, gamma=config.GAMMA,
                policy_kwargs=net.ppo_policy_kwargs(), seed=0, device="cpu", verbose=0)
    rec.write_run_config({"n_steps": 32}, train_env=env)
    model.learn(10_000, callback=[TrainEpisodeLogger(rec), EvalCurveCallback(rec, total_steps=64, eval_freq=32,
                                                                              n_final=12, verbose=0)])
    rec.close()
    assert model.num_timesteps == 64  # stopped at exactly the budget
    ev = pd.read_csv(rec.dir / "eval.csv")
    assert list(ev["step"]) == [0, 32, 64]
    assert len(pd.read_csv(rec.dir / "final_eval.csv")) == 1
    cells = pd.read_csv(rec.dir / "eval_cells.csv")
    assert len(cells) == 4 * 12 and set(cells["phase"]) == {"eval", "final"}  # 3 evaluations + final
    assert len(pd.read_csv(rec.dir / "train_episodes.csv")) >= 1
    assert (rec.dir / "ckpt" / "step_64.zip").exists() and (rec.dir / "learning_curve.png").exists()
    # full battle logs: every evaluation battle, in one folder per evaluation, with an index
    from vgc import battle_logs
    logs = rec.dir / "battle_logs"
    # (train/ appears from the BATTLE_LOG_TRAIN_EVERY-th training battle on; a 64-step run has fewer battles)
    assert {"eval_0000000", "eval_0000032", "eval_0000064", "final"} <= {p.name for p in logs.iterdir()}
    final = sorted((logs / "final").glob("*.log.gz"))
    assert len(final) == 12 and len(pd.read_csv(logs / "final" / "index.csv")) == 12
    text = battle_logs.read(final[0])
    assert text.startswith(">battle-") and "|turn|1" in text and ("|win|" in text or "|tie" in text)
    assert "battle-log-data" in battle_logs.to_html(text)
    # the saved checkpoint reloads and acts legally
    loaded = PPO.load(rec.dir / "ckpt" / "step_64.zip", device="cpu")
    obs, _ = env.reset()
    a = greedy_policy_fn(loaded)(obs, obs["action_mask"])
    m = obs["action_mask"].reshape(2, -1)
    assert m[0, a[0]] and m[1, a[1]]
    env.close()
    torch.set_num_threads(4)
