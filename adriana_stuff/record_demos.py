"""Step 1 of BC -> PPO: record the mediocre scripted Perish pilot (the demonstrator) in the shared env.

    venv/bin/python -m adriana_stuff.record_demos --env A
    venv/bin/python -m adriana_stuff.record_demos --env B
    venv/bin/python -m adriana_stuff.record_demos --env A --battles 6 --no-eval     # quick smoke test

The demonstrator is Kabir's PerishPilot with epsilon > 0: with probability epsilon per slot per decision its
scripted action is replaced by a random legal one (pilots.py "demonstrator mode"). It plays the training teams
(01-07) against the training opponent pool, exactly like the learners do.

Writes to adriana_stuff/demos/:
    demos_<env>.npz    observation (N, 7092) float16, action_mask (N, 214) int8, action (N, 2) int64 (the joint
                       action the env actually executed), battle (N,) battle index, outcome (n_battles,)
    demos_<env>.json   settings + the demonstrator's win rate on its own training battles and on the held-out
                       evaluation (the "demonstrator line" for the plots)
"""

import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np

from vgc import config
from vgc.env import make_env
from vgc.evaluate import evaluate, make_eval_env
from vgc.metrics import wilson
from vgc.pilots import PerishPilot
from vgc.recorder import git_state, jsonable, seed_everything

LOCAL_ROOT = Path(__file__).resolve().parent
DEMO_DIR = LOCAL_ROOT / "demos"
DEFAULT_EPSILON = 0.2  # mediocre on purpose: leaves PPO room to improve on its teacher
DEFAULT_BATTLES = 800  # ~12 decisions per battle -> ~10k decisions


def demo_paths(env_name, demo_dir=DEMO_DIR):
    return demo_dir / f"demos_{env_name}.npz", demo_dir / f"demos_{env_name}.json"


def record(env_name, n_battles, epsilon, seed):
    """Play n_battles with the epsilon-pilot on the training teams; return arrays + per-battle records."""
    env = make_env(env_name, "train", seed, arm="demo", monitor=False)
    pilot = PerishPilot(epsilon=epsilon, seed=seed)
    obs_rows, mask_rows, act_rows, battle_idx, records = [], [], [], [], []
    start = time.time()
    try:
        for b in range(n_battles):
            obs, _ = env.reset()
            done = False
            while not done:
                mask = obs["action_mask"]
                action = pilot.choose(env.get_wrapper_attr("battle"), mask)
                next_obs, _, terminated, truncated, info = env.step(action)
                obs_rows.append(obs["observation"].astype(np.float16))
                mask_rows.append(mask.astype(np.int8))
                act_rows.append(np.asarray(info["executed_action"], dtype=np.int64))
                battle_idx.append(b)
                obs, done = next_obs, terminated or truncated
            records.append(info["battle_end"])
            if (b + 1) % 50 == 0 or b + 1 == n_battles:
                wins = sum(r["outcome"] == 1 for r in records)
                print(f"[demos {env_name}] {b + 1}/{n_battles} battles, {len(act_rows)} decisions, "
                      f"win rate so far {wins / len(records):.3f}, {time.time() - start:.0f} s", flush=True)
    finally:
        env.close()
    arrays = dict(observation=np.stack(obs_rows), action_mask=np.stack(mask_rows), action=np.stack(act_rows),
                  battle=np.asarray(battle_idx, dtype=np.int32),
                  outcome=np.asarray([r["outcome"] for r in records], dtype=np.int8))
    return arrays, records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", required=True, choices=config.ENVS)
    parser.add_argument("--battles", type=int, default=DEFAULT_BATTLES)
    parser.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    parser.add_argument("--seed", type=int, default=0, help="demo seed (teams/opponent draws, random actions)")
    parser.add_argument("--no-eval", action="store_true", help="skip the held-out demonstrator evaluation")
    parser.add_argument("--n-eval", type=int, default=config.N_FINAL_EVAL,
                        help="held-out evaluation battles for the demonstrator line")
    parser.add_argument("--out", type=Path, default=DEMO_DIR)
    args = parser.parse_args()
    try:
        with socket.create_connection(("localhost", config.SHOWDOWN_PORT), timeout=2):
            pass
    except OSError:
        parser.error(f"Showdown is not running on localhost:{config.SHOWDOWN_PORT}. "
                     "Start it in another terminal: bash scripts/start_showdown.sh")
    npz_path, json_path = demo_paths(args.env, args.out)
    if npz_path.exists():
        parser.error(f"{npz_path} exists; delete it first if you really want to re-record")
    args.out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    arrays, records = record(args.env, args.battles, args.epsilon, args.seed)
    np.savez_compressed(npz_path, **arrays)
    wins = int((arrays["outcome"] == 1).sum())
    lo, hi = wilson(wins, len(records))
    summary = dict(env=args.env, epsilon=args.epsilon, seed=args.seed, battles=len(records),
                   decisions=int(len(arrays["action"])), train_win_rate=wins / len(records),
                   train_wilson=[lo, hi], opponent_pool=config.OPPONENT, git=git_state(),
                   perish_song_used_share=float(np.mean([bool(r.get("perish_song_used")) for r in records])))
    print(f"[demos {args.env}] saved {summary['decisions']} decisions from {len(records)} battles to {npz_path}")

    if not args.no_eval:
        # The demonstrator line: same held-out teams x opponents as every arm's evaluation.
        eval_env = make_eval_env(args.env, seed=args.seed, arm="demoev")
        try:
            pilot = PerishPilot(epsilon=args.epsilon, seed=args.seed + 1)
            result = evaluate(pilot.as_policy(eval_env), env=eval_env, n=args.n_eval)
        finally:
            eval_env.close()
        summary["heldout_eval"] = result
        print(f"[demos {args.env}] demonstrator held-out win rate {result['win_rate']:.3f} "
              f"[{result['wilson_low']:.3f}, {result['wilson_high']:.3f}], "
              f"perish use {result['perish_use_rate']:.2f}")
    json_path.write_text(json.dumps(jsonable(summary), indent=2))
    print(f"[demos {args.env}] summary in {json_path}")


if __name__ == "__main__":
    main()
