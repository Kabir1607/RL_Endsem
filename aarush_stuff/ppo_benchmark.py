"""Measure PPO rollout collection, environment waits, and updates."""

import csv
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnvWrapper


class TimedEnv(VecEnvWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.step_seconds = 0.0

    def reset(self):
        return self.venv.reset()

    def step_async(self, actions):
        self.step_started = perf_counter()
        return self.venv.step_async(actions)

    def step_wait(self):
        result = self.venv.step_wait()
        self.step_seconds += perf_counter() - self.step_started
        return result


def resident_mib(pids):
    """Sample summed RSS for the learner and Python workers on Linux."""
    kib = 0
    for pid in pids:
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except OSError:
            return None
        rss = next((line for line in status.splitlines() if line.startswith("VmRSS:")), None)
        if rss is None:
            return None
        kib += int(rss.split()[1])
    return kib / 1024


class BenchmarkPPO(PPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timings = []
        self.pids = [os.getpid(), *(p.pid for p in getattr(self.env.venv, "processes", ()))]

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        self._sync()
        started = perf_counter()
        env_started = env.step_seconds
        collected = super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)
        self._sync()
        self.rollout_seconds = perf_counter() - started
        self.env_step_seconds = env.step_seconds - env_started
        self.rollout_rss = resident_mib(self.pids)
        return collected

    def train(self):
        self._sync()
        started = perf_counter()
        super().train()
        self._sync()
        update_seconds = perf_counter() - started
        rss = [v for v in (self.rollout_rss, resident_mib(self.pids)) if v is not None]
        self.timings.append(dict(
            rollout=len(self.timings) + 1, step=self.num_timesteps, decisions=self.n_steps * self.n_envs,
            rollout_seconds=self.rollout_seconds, env_step_seconds=self.env_step_seconds,
            update_seconds=update_seconds, sampled_rss_mib=max(rss, default=None),
        ))
        print(f"[benchmark] step {self.num_timesteps:,} | rollout {self.rollout_seconds:.2f}s "
              f"(environment {self.env_step_seconds:.2f}s) | update {update_seconds:.2f}s", flush=True)


def save_benchmark(path, rows, warmup_rollouts):
    measured = rows[warmup_rollouts:]
    totals = {key: sum(row[key] for row in measured)
              for key in ("decisions", "rollout_seconds", "env_step_seconds", "update_seconds")}
    seconds = totals["rollout_seconds"] + totals["update_seconds"]
    summary = dict(
        warmup_rollouts=warmup_rollouts, measured_rollouts=len(measured), **totals,
        train_seconds=seconds, decisions_per_second=totals["decisions"] / seconds,
        peak_sampled_rss_mib=max((row["sampled_rss_mib"] for row in measured
                                  if row["sampled_rss_mib"] is not None), default=None),
    )
    with (path / "throughput.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (path / "throughput.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
