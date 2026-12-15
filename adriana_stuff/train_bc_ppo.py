"""Step 3 of BC -> PPO: start PPO from the BC weights, warm up the critic first, then fine-tune everything.

    venv/bin/python -m adriana_stuff.train_bc_ppo --env A --seed 0
    venv/bin/python -m adriana_stuff.train_bc_ppo --env A --seed 0 --profile smoke     # quick check

Identical to Aarush's PPO (aarush_stuff/train_ppo.py: same network, PPO settings, budget, evaluation and logging,
baseline reward) except for two things:
1. the policy starts from adriana_stuff/bc_models/bc_<env>_s<seed>.pt (the actor copies the demonstrator);
2. critic warm-up: for the first --warmup steps only the critic learns (policy.actor_grad = False makes the
   actor's log-probabilities carry no gradient, so PPO's update only changes the value network). After that the
   actor is unfrozen and PPO trains normally. The warm-up steps count towards the same 200k budget.

The step-0 evaluation in eval.csv is the loaded BC policy: it should be close to the demonstrator's win rate
(adriana_stuff/demos/demos_<env>.json). If it is far below, the BC weights did not load or BC failed.

Runs go to adriana_stuff/runs/bcppo_<env>_baseline_s<seed>[_<profile>]/ in the common run format.
"""

import argparse
import socket
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from vgc import config
from vgc.callbacks import TrainEpisodeLogger
from vgc.env import make_env
from vgc.recorder import seed_everything
from vgc.teams import parse_pool

from aarush_stuff import policy
from aarush_stuff.ppo_settings import DEFAULT_PATH, load_settings
from aarush_stuff.recording import PPORunRecorder
from aarush_stuff.train_ppo import PPOEvaluation
from adriana_stuff.train_bc import bc_paths

LOCAL_ROOT = Path(__file__).resolve().parent
ARM = "bcppo"
DEFAULT_WARMUP = 20_000  # 10 PPO rollouts of 2,000 decisions: critic only


class CriticWarmup(BaseCallback):
    """Freeze the actor until `warmup` decisions have been collected, then unfreeze it.

    SB3 calls _on_rollout_end just before each PPO update, so the first update with a trainable actor is the one
    after the first rollout that ends beyond `warmup`."""

    def __init__(self, warmup, verbose=1):
        super().__init__(verbose)
        self.warmup = warmup

    def _on_training_start(self):
        self.model.policy.actor_grad = self.warmup <= 0
        if self.verbose:
            print(f"[warm-up] actor {'trainable' if self.model.policy.actor_grad else 'frozen'} at step 0", flush=True)

    def _on_rollout_end(self):
        if not self.model.policy.actor_grad and self.num_timesteps > self.warmup:
            self.model.policy.actor_grad = True
            if self.verbose:
                print(f"[warm-up] critic warmed up; actor unfrozen at step {self.num_timesteps}", flush=True)

    def _on_step(self):
        return True


def make_worker(env_name, seed, rank, threads, *, reward):
    if threads is not None:
        torch.set_num_threads(threads)
    return make_env(env_name, "train", seed + rank * len(config.SEEDS), reward=reward, arm=ARM)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", required=True, choices=config.ENVS)
    parser.add_argument("--seed", required=True, type=int, choices=config.SEEDS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP, help="critic-only decisions at the start")
    parser.add_argument("--bc", type=Path, help="BC weights (default adriana_stuff/bc_models/bc_<env>_s<seed>.pt)")
    parser.add_argument("--config", type=Path, default=DEFAULT_PATH, help="Aarush's PPO TOML (same for both arms)")
    parser.add_argument("--variant", action="append", default=[], help="same --variant flags as Aarush's runs")
    parser.add_argument("--profile", choices=("main", "smoke", "pilot"), default="main")
    parser.add_argument("--runs-dir", type=Path, default=LOCAL_ROOT / "runs")
    parser.add_argument("--total-steps", type=int,
                        help="override the budget (multiple of eval_freq); the run keeps its name, the cap is in run_config")
    args = parser.parse_args()
    reward = "baseline"  # the plan: BC -> PPO uses the baseline potential
    bc_path = args.bc or bc_paths(args.env, args.seed)[0]
    if not bc_path.is_file():
        parser.error(f"BC weights not found: {bc_path}. Run adriana_stuff.train_bc first.")
    cells = len(config.EVAL_TEAMS[args.env]) * len(parse_pool(config.EVAL_OPPONENTS))
    settings = load_settings(args.config, args.profile, args.variant, cells)
    try:
        with socket.create_connection(("localhost", config.SHOWDOWN_PORT), timeout=2):
            pass
    except OSError:
        parser.error(f"Showdown is not running on localhost:{config.SHOWDOWN_PORT}. "
                     "Start it in another terminal: bash scripts/start_showdown.sh")

    runtime, rollout, budget = settings["runtime"], settings["rollout"], settings["budget"]
    if args.total_steps:
        if args.total_steps % budget["eval_freq"]:
            parser.error(f"--total-steps must be a multiple of eval_freq ({budget['eval_freq']})")
        budget["total_steps"] = args.total_steps
    warmup = min(args.warmup, budget["total_steps"] // 2)  # smoke/pilot profiles are short
    workers = rollout["workers"]
    worker_threads = runtime["worker_threads"] if workers > 1 else None
    seed_everything(args.seed)
    torch.set_num_threads(runtime["learner_threads"])
    device = policy.device(runtime["device"])
    ppo_kwargs = dict(**settings["optimizer"], gamma=config.GAMMA,
                      n_steps=rollout["steps_per_update"] // workers,
                      policy_kwargs=policy.ppo_policy_kwargs(settings["model"]))
    factories = [partial(make_worker, args.env, args.seed, rank, worker_threads, reward=reward)
                 for rank in range(workers)]
    suffix = "_".join(([args.profile] if args.profile != "main" else []) + args.variant)

    with ExitStack() as resources:
        train_env = DummyVecEnv(factories) if workers == 1 else SubprocVecEnv(factories, start_method="spawn")
        resources.callback(train_env.close)
        rec = PPORunRecorder(ARM, args.env, reward, args.seed, suffix=suffix, n_eval=budget["n_eval"],
                             runs_dir=args.runs_dir)
        resources.callback(rec.close)
        model = PPO(policy.TunablePolicy, train_env, seed=args.seed, device=device, **ppo_kwargs)
        model.policy.load_state_dict(torch.load(bc_path, map_location=device))  # strict: same network or error
        rec.write_run_config(ppo_kwargs, train_env=train_env,
                             extra=dict(profile=args.profile, variants=args.variant, settings=settings,
                                        bc_weights=str(bc_path), critic_warmup_steps=warmup,
                                        total_steps=budget["total_steps"], eval_freq=budget["eval_freq"],
                                        n_final=budget["n_final"], device=str(device)))
        print(f"{rec.run_id}: {budget['total_steps']:,} decision steps from {bc_path.name}, "
              f"critic warm-up {warmup:,} steps", flush=True)
        callbacks = [CriticWarmup(warmup), TrainEpisodeLogger(rec),
                     PPOEvaluation(rec, total_steps=budget["total_steps"], eval_freq=budget["eval_freq"],
                                   n_final=budget["n_final"])]
        model.learn(budget["total_steps"], callback=callbacks)


if __name__ == "__main__":
    main()
