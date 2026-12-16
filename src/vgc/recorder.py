"""RunRecorder: everything a training run writes (context.md Section 9), independent of the algorithm.

    runs/<arm>_<env>_<reward>_s<seed>[_<suffix>]/
        run_config.json      every config value, hyperparameters, git commit + dirty flag, submodule
                             commits, library versions, accounts
        eval.csv             one row per in-training evaluation (step 0 and every EVAL_FREQ steps)
        eval_cells.csv       per evaluation, one row per held-out team x opponent agent (long format)
        train_episodes.csv   one row per training battle
        final_eval.csv       the end-of-run evaluation (N_FINAL_EVAL battles)
        learning_curve.png   redrawn after every evaluation
        diagnostics.csv      optional algorithm scalars (step, key, value)
        ckpt/                checkpoints (git-ignored)
        battle_logs/         full battle logs (gzipped Showdown protocol + index.csv per folder): eval_<step>/,
                             final/, train/ (every BATTLE_LOG_TRAIN_EVERY-th battle); view with scripts/replay.py

PPO-family arms use it through the SB3 callbacks in callbacks.py; DDQN calls it directly:

    rec = RunRecorder("ddqn", "A", "baseline", seed=0)
    rec.write_run_config(hyperparameters, train_env=env)
    rec.evaluate(0, policy_fn, save_checkpoint)          # then every EVAL_FREQ steps
    rec.episode_end(step, info["battle_end"])            # after every training battle
    rec.final(step, policy_fn); rec.close()
"""

import csv
import json
import platform
import random
import shutil
import subprocess
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from vgc import config
from vgc.evaluate import CELL_FIELDS, EVAL_FIELDS, evaluate, final_evaluation, make_eval_env
from vgc.teams import pool_label
from vgc.plotting import plot_run

RUN_KEYS = ["run_id", "arm", "env", "reward", "seed"]
EPISODE_FIELDS = ["step", "battle_idx", "opp_team", "opponent", "outcome", "len_steps", "len_turns", "disc_shaping_sum",
                  "ep_return_shaped", "perish_song_used", "perish_faints", "fallback_count", "truncated"]
EVAL_ROW_FIELDS = [*RUN_KEYS, "opponent", "step", "battles_trained", *EVAL_FIELDS, "wall_time_s"]
FINAL_ROW_FIELDS = EVAL_ROW_FIELDS
CELLS_ROW_FIELDS = [*RUN_KEYS, "phase", "step", *CELL_FIELDS]
PACKAGES = ["poke-env", "stable-baselines3", "sb3-contrib", "gymnasium", "torch", "numpy", "pandas"]
TRACKED_PATHS = ["src", "perish_study_teams", "showdown-custom-formats.ts", "requirements.txt", "pyproject.toml"]


def seed_everything(seed):
    """Seed random, numpy and torch from one value (invariant 9). Showdown's battle RNG is not seeded."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config.TORCH_THREADS)


def _git(*args, cwd=config.ROOT):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True).stdout.strip()


def git_state():
    return dict(
        commit=_git("rev-parse", "HEAD"),
        dirty=bool(_git("status", "--porcelain", "--", *TRACKED_PATHS)),
        vgc_bench=_git("rev-parse", "HEAD", cwd=config.VGCBENCH_DIR),
        showdown=_git("rev-parse", "HEAD", cwd=config.ROOT / "pokemon-showdown"),
    )


def jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, range)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value if isinstance(value, (str, int, float, bool, type(None))) else repr(value)


def _accounts(env):
    meta = env.get_wrapper_attr("meta")
    return list(meta["accounts"])


class RunRecorder:
    """Owns runs/<run_id>/ and the evaluation env of one run.

    arm, env, reward, seed identify the run (run_id = config.run_id(...), plus _<suffix>).
    opponent: the training opponent pool (recorded); evaluation uses eval_opponent (training agents plus the
    held-out agent).
    eval_env: None = build one (role "eval" accounts); pass False to record without evaluating (tests).
    overwrite: delete an existing non-empty run directory instead of refusing to start.
    n_eval: battles per in-training evaluation (config.N_EVAL; smaller only for smoke runs).
    """

    def __init__(self, arm, env, reward, seed, suffix="", opponent=config.OPPONENT, overwrite=False,
                 eval_env=None, runs_dir=None, n_eval=config.N_EVAL, eval_opponent=config.EVAL_OPPONENTS):
        self.arm, self.env, self.reward, self.seed = arm, env, reward, seed
        self.run_id = config.run_id(arm, env, reward, seed) + (f"_{suffix}" if suffix else "")
        self.dir = Path(runs_dir or config.RUNS_DIR) / self.run_id
        if self.dir.exists() and any(self.dir.iterdir()):
            if not overwrite:
                raise FileExistsError(f"{self.dir} already has results; pass overwrite=True to replace them")
            shutil.rmtree(self.dir)
        (self.dir / "ckpt").mkdir(parents=True)
        self.opponent = pool_label(eval_opponent)  # the "opponent" column of eval.csv: who evaluation plays
        self.train_opponent = opponent
        self.eval_opponent = eval_opponent
        self.n_eval = n_eval
        self.eval_env = make_eval_env(env, seed, arm, eval_opponent, reward) if eval_env is None else eval_env
        self.battles = 0
        self.t0 = time.time()
        self._episodes_file = (self.dir / "train_episodes.csv").open("w", newline="")
        self._episodes = csv.DictWriter(self._episodes_file, EPISODE_FIELDS, extrasaction="ignore")
        self._episodes.writeheader()
        for name, fields in (("eval.csv", EVAL_ROW_FIELDS), ("final_eval.csv", FINAL_ROW_FIELDS),
                             ("eval_cells.csv", CELLS_ROW_FIELDS)):
            with (self.dir / name).open("w", newline="") as f:
                csv.DictWriter(f, fields).writeheader()
        self._diagnostics = None

    @property
    def keys(self):
        return dict(run_id=self.run_id, arm=self.arm, env=self.env, reward=self.reward, seed=self.seed)

    # ---------- what the trainer calls ----------

    def write_run_config(self, hyperparameters, train_env=None, extra=None):
        """run_config.json: every config value, the arm's hyperparameters, git state, versions, accounts."""
        accounts = {}
        if self.eval_env:
            accounts["eval"] = _accounts(self.eval_env)
        if train_env is not None:
            accounts["train"] = _accounts(train_env)
            train_env.get_wrapper_attr("set_battle_log")(self.dir / "battle_logs" / "train",
                                                         config.BATTLE_LOG_TRAIN_EVERY, phase="train")
        cfg = {k: v for k, v in vars(config).items() if k.isupper()}
        data = dict(**self.keys, opponent=self.opponent, train_opponent_pool=self.train_opponent,
                    eval_opponent_pool=self.eval_opponent, heldout_opponents=config.HELDOUT_OPPONENTS, n_eval=self.n_eval, hyperparameters=hyperparameters, config=cfg,
                    extra=extra or {}, git=git_state(), accounts=accounts, python=platform.python_version(),
                    versions={p: metadata.version(p) for p in PACKAGES},
                    started=time.strftime("%Y-%m-%d %H:%M:%S"))
        (self.dir / "run_config.json").write_text(json.dumps(jsonable(data), indent=2))
        if data["git"]["dirty"]:
            print(f"WARNING: uncommitted changes in {TRACKED_PATHS}; {self.run_id} can't be traced to a "
                  "commit. Commit before the main runs (invariant 12).", flush=True)
        return data

    def episode_end(self, step, battle_end):
        """Call at the end of every training battle with info["battle_end"]."""
        self.battles += 1
        self._episodes.writerow(dict(battle_end, step=step, battle_idx=self.battles))
        self._episodes_file.flush()

    def evaluate(self, step, policy_fn, save_checkpoint=None):
        """In-training evaluation (N_EVAL stratified battles), then eval.csv row, checkpoint, plot.

        save_checkpoint(path_without_suffix) saves the model; the arm picks the file format.
        """
        self._log_eval(f"eval_{step:07d}", step)
        summary = evaluate(policy_fn, env=self.eval_env, n=self.n_eval)
        row = self.record_eval(step, summary)
        if save_checkpoint is not None:
            save_checkpoint(self.dir / "ckpt" / f"step_{step}")
        return row

    def record_eval(self, step, summary):
        """Append an evaluation summary (evaluate.EVAL_FIELDS) to eval.csv and redraw the plot."""
        row = dict(**self.keys, opponent=self.opponent, step=step, battles_trained=self.battles,
                   **{k: summary[k] for k in EVAL_FIELDS}, wall_time_s=round(time.time() - self.t0, 1))
        with (self.dir / "eval.csv").open("a", newline="") as f:
            csv.DictWriter(f, EVAL_ROW_FIELDS).writerow(row)
        self._write_cells("eval", step, summary)
        plot_run(self.dir)
        return row

    def _write_cells(self, phase, step, summary):
        with (self.dir / "eval_cells.csv").open("a", newline="") as f:
            csv.DictWriter(f, CELLS_ROW_FIELDS).writerows(
                dict(**self.keys, phase=phase, step=step, **c) for c in summary.get("cells", []))

    def final(self, step, policy_fn, n=config.N_FINAL_EVAL):
        """Final evaluation of the last policy (N_FINAL_EVAL battles); writes final_eval.csv."""
        self._log_eval("final", step)
        summary = final_evaluation(policy_fn, self.eval_env, n)
        row = dict(**self.keys, opponent=self.opponent, step=step, battles_trained=self.battles,
                   **{k: summary[k] for k in EVAL_FIELDS}, wall_time_s=round(time.time() - self.t0, 1))
        with (self.dir / "final_eval.csv").open("a", newline="") as f:
            csv.DictWriter(f, FINAL_ROW_FIELDS).writerow(row)
        self._write_cells("final", step, summary)
        return row

    def _log_eval(self, folder, step):
        if self.eval_env and config.BATTLE_LOG_EVAL:
            self.eval_env.get_wrapper_attr("set_battle_log")(self.dir / "battle_logs" / folder, 1,
                                                             phase=folder.split("_")[0], step=step)

    def log_scalars(self, step, values):
        """Optional algorithm diagnostics (losses, epsilon, KL, ...), long format: diagnostics.csv."""
        if self._diagnostics is None:
            self._diagnostics_file = (self.dir / "diagnostics.csv").open("w", newline="")
            self._diagnostics = csv.writer(self._diagnostics_file)
            self._diagnostics.writerow(["step", "key", "value"])
        self._diagnostics.writerows([step, k, jsonable(v)] for k, v in values.items())
        self._diagnostics_file.flush()

    def close(self):
        self._episodes_file.close()
        if self._diagnostics is not None:
            self._diagnostics_file.close()
        if self.eval_env:
            self.eval_env.close()
