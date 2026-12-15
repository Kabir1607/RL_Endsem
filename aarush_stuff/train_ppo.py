"""Train PPO from scratch on the shared doubles environment.

    PYTHONPATH=src python -m aarush_stuff.train_ppo --env A --seed 0
    PYTHONPATH=src python -m aarush_stuff.train_ppo --env A --seed 0 --reward perish --profile smoke
    PYTHONPATH=src python -m aarush_stuff.train_ppo --env A --seed 0 --profile benchmark --variant workers4
"""

import argparse
import re
import socket
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from vgc import actions, config
from vgc.callbacks import EvalCurveCallback, TrainEpisodeLogger, greedy_policy_fn
from vgc.env import make_env
from vgc.opponents import CHECKPOINTS, checkpoint_path
from vgc.recorder import seed_everything
from vgc.reward import KINDS
from vgc.teams import parse_pool

from aarush_stuff import policy
from aarush_stuff.ppo_benchmark import BenchmarkPPO, TimedEnv, save_benchmark
from aarush_stuff.ppo_settings import DEFAULT_PATH, LOCAL_ROOT, load_settings
from aarush_stuff.recording import PPORunRecorder


class PPOEvaluation(EvalCurveCallback):
    """Evaluate trained checkpoints and estimate exploration on their greedy evaluation states."""

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps % self.eval_freq == 0:
            self._evaluate()

    def _on_training_end(self):
        self.model.policy.set_training_mode(False)
        self._evaluate()
        super()._on_training_end()

    def _evaluate(self):
        self.decisions = self.song_eligible = self.sampled_song = 0
        self.entropy_sum = 0.0
        # Diagnostic sampling must leave the next PPO rollout's random stream intact.
        device = self.model.device
        cuda_devices = []
        if device.type == "cuda":
            cuda_devices.append(device.index if device.index is not None else torch.cuda.current_device())
        with torch.random.fork_rng(devices=cuda_devices):
            row = self.recorder.evaluate(self.num_timesteps, self.evaluation_policy(), self.model.save)
        for key in ("win_rate", "wilson_low", "wilson_high", "perish_use_rate"):
            self.logger.record(f"eval/{key}", row[key])
        if self.verbose:
            print(f"[eval] step {self.num_timesteps}: win rate {row['win_rate']:.3f} "
                  f"[{row['wilson_low']:.3f}, {row['wilson_high']:.3f}] "
                  f"perish use {row['perish_use_rate']:.2f}", flush=True)
        self.recorder.log_scalars(self.num_timesteps, {
            "policy_entropy": self.entropy_sum / self.decisions if self.decisions else None,
            "perish_song_probability": self.sampled_song / self.song_eligible if self.song_eligible else None,
            "perish_song_eligible_decisions": self.song_eligible,
        })

    def evaluation_policy(self):
        greedy = greedy_policy_fn(self.model)
        policy = self.model.policy
        env = self.recorder.eval_env

        @torch.no_grad()
        def act(obs, mask):
            batch, _ = policy.obs_to_tensor(obs)
            sampled, _, log_prob = policy.forward(batch, deterministic=False)
            self.decisions += 1
            self.entropy_sum -= log_prob.item()
            battle = env.get_wrapper_attr("battle")
            slot_masks = actions.split(mask)
            for slot, mon in enumerate(battle.active_pokemon):
                if mon is None or "perishsong" not in mon.moves:
                    continue
                move = list(mon.moves).index("perishsong")
                if move >= 4:
                    continue
                start = actions.move_action(move, -2)
                stop = actions.move_action(move, 2) + 1
                if slot_masks[slot, start:stop].any():
                    self.song_eligible += 1
                    self.sampled_song += int(start <= sampled[0, slot].item() < stop)
                    break
            return greedy(obs, mask)

        return act


def make_worker(env_name, seed, rank, threads, *, reward):
    if threads is not None:
        torch.set_num_threads(threads)
    # Keep the first worker's opponent and team streams consistent across worker counts.
    worker_seed = seed + rank * len(config.SEEDS)
    return make_env(env_name, "train", worker_seed, reward=reward, arm="ppo")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", required=True, choices=config.ENVS)
    parser.add_argument("--reward", choices=KINDS, default="baseline", help="shared reward mode (default: baseline)")
    parser.add_argument("--seed", required=True, type=int, choices=config.SEEDS)
    parser.add_argument("--config", type=Path, default=DEFAULT_PATH, help="PPO TOML settings")
    parser.add_argument("--runs-dir", type=Path, default=LOCAL_ROOT / "runs", help="where to write run outputs")
    parser.add_argument("--profile", choices=("main", "smoke", "benchmark", "pilot"), default="main")
    parser.add_argument("--variant", action="append", default=[], help="named TOML override; repeat to combine")
    parser.add_argument("--device", help="override the device in the TOML settings")
    parser.add_argument("--suffix", help="append a label to distinguish repeat runs")
    args = parser.parse_args()
    benchmark = args.profile == "benchmark"
    cells = len(config.EVAL_TEAMS[args.env]) * len(parse_pool(config.EVAL_OPPONENTS))
    try:
        settings = load_settings(args.config, args.profile, args.variant, cells)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    if args.suffix and not re.fullmatch(r"[a-zA-Z0-9_-]+", args.suffix):
        parser.error("--suffix must contain only letters, numbers, dashes, and underscores")
    suffix = "_".join(([args.profile] if args.profile != "main" else []) + args.variant
                      + ([args.suffix] if args.suffix else []))
    try:
        with socket.create_connection(("localhost", config.SHOWDOWN_PORT), timeout=2):
            pass
    except OSError as exc:
        parser.error(f"Showdown is unavailable on localhost:{config.SHOWDOWN_PORT}: {exc}. "
                     "Start it with bash scripts/start_showdown.sh.")
    required_pool = config.OPPONENT if benchmark else config.EVAL_OPPONENTS
    missing = [name for name, _ in parse_pool(required_pool)
               if name in CHECKPOINTS and not checkpoint_path(name).is_file()]
    if missing:
        parser.error(f'Opponent models missing: {", ".join(missing)}. Run bash scripts/setup.sh.')

    runtime, rollout, budget = settings["runtime"], settings["rollout"], settings["budget"]
    workers = rollout["workers"]
    worker_threads = runtime["worker_threads"] if workers > 1 else None
    seed_everything(args.seed)
    torch.set_num_threads(runtime["learner_threads"])
    device_request = args.device or runtime["device"]
    device = policy.device(device_request)
    policy_kwargs = policy.ppo_policy_kwargs(settings["model"])
    ppo_kwargs = dict(**settings["optimizer"], gamma=config.GAMMA,
                      n_steps=rollout["steps_per_update"] // workers, policy_kwargs=policy_kwargs)
    factories = [partial(make_worker, args.env, args.seed, rank, worker_threads, reward=args.reward)
                 for rank in range(workers)]

    with ExitStack() as resources:
        train_env = DummyVecEnv(factories) if workers == 1 else SubprocVecEnv(factories, start_method="spawn")
        resources.callback(train_env.close)
        rec = PPORunRecorder("ppo", args.env, args.reward, args.seed, suffix=suffix, n_eval=budget["n_eval"],
                             runs_dir=args.runs_dir, eval_env=False if benchmark else None)
        resources.callback(rec.close)
        callbacks = [TrainEpisodeLogger(rec)]
        if benchmark:
            model = BenchmarkPPO(policy.TunablePolicy, TimedEnv(train_env), seed=args.seed, device=device, **ppo_kwargs)
        else:
            model = PPO(policy.TunablePolicy, train_env, seed=args.seed, device=device, **ppo_kwargs)
            callbacks.append(PPOEvaluation(rec, total_steps=budget["total_steps"], eval_freq=budget["eval_freq"],
                                           n_final=budget["n_final"]))
        parameters = sum(parameter.numel() for parameter in model.policy.parameters() if parameter.requires_grad)
        source_hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(LOCAL_ROOT.glob("*.py"))}
        rec.write_run_config(ppo_kwargs, train_env=train_env,
                             extra=dict(profile=args.profile, variants=args.variant, config_file=str(args.config),
                                        settings=settings, total_steps=budget["total_steps"],
                                        eval_freq=None if benchmark else budget["eval_freq"],
                                        n_final=None if benchmark else budget["n_final"],
                                        device_requested=device_request, device=str(device),
                                        trainable_parameters=parameters, local_source_sha256=source_hashes))
        print(f'{rec.run_id}: {budget["total_steps"]:,} decision steps on {device} with {workers} env worker(s)',
              flush=True)
        model.learn(budget["total_steps"], callback=callbacks)
        if benchmark:
            result = save_benchmark(rec.dir, model.timings, budget["warmup_rollouts"])
            print(f'{result["decisions_per_second"]:.1f} decisions/s after warmup ({rec.dir / "throughput.json"})',
                  flush=True)


if __name__ == "__main__":
    main()
