"""Run a grid of DDQN runs in parallel on one GPU, as separate processes (one Python process per run uses
about one CPU core and a small share of the GPU, so parallel runs scale until RAM runs out).

A job is started only when /proc/meminfo's MemAvailable covers its estimated footprint (float16 replay +
process overhead) plus a safety margin, so a new run never pushes running ones into swap. Finished runs
(final_eval.csv has a row) are skipped. Main-profile runs refuse uncommitted changes to the tracked paths
(invariant 12) unless --allow-dirty.

    # dry run: show the job list and memory estimates
    venv/bin/python scripts/run_ddqn_batch.py --envs A --seeds 0 1 2 --arms ddqn ddqnper --parallel 2 --dry-run
    # detached, survives a closed terminal / lid (as in the midsem):
    setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch \\
        venv/bin/python scripts/run_ddqn_batch.py --envs A --seeds 0 1 2 --arms ddqn ddqnper --parallel 2 \\
        > runs/_batch/batch.log 2>&1 &

Per-run output goes to runs/_batch/<run_id>.log; runs/_batch/status.csv is rewritten on every change.
"""

import argparse
import csv
import itertools
import subprocess
import sys
import time
from pathlib import Path

from vgc import config, encoder
from vgc.ddqn.agent import DDQNSettings
from vgc.recorder import git_state

BATCH_DIR = config.RUNS_DIR / "_batch"
PROCESS_OVERHEAD_GB = 1.8  # measured: a 50k-step run's process is ~2.0 GB RSS including its 0.66 GB replay
MARGIN_GB = 1.0
POLL_S = 30


def mem_available_gb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError("MemAvailable not found")


def footprint_gb(settings):
    rows = settings.capacity + settings.capacity // config.MAX_EPISODE_STEPS + 2
    itemsize = 2 if settings.obs_dtype == "float16" else 4
    return rows * encoder.OBS_LEN * itemsize / 2**30 + PROCESS_OVERHEAD_GB


def run_id(arm, env, reward, seed, profile):
    return config.run_id(arm, env, reward, seed) + ("" if profile == "main" else f"_{profile}")


def finished(rid):
    f = config.RUNS_DIR / rid / "final_eval.csv"
    return f.exists() and len(f.read_text().strip().splitlines()) >= 2


def write_status(jobs):
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    with open(BATCH_DIR / "status.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["run_id", "state", "pid", "started", "ended", "returncode", "footprint_gb"])
        w.writeheader()
        for j in jobs:
            w.writerow({k: j.get(k) for k in w.fieldnames})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", nargs="+", default=["A"], choices=config.ENVS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(config.DDQN_SEEDS))
    ap.add_argument("--arms", nargs="+", default=["ddqn", "ddqnper"], choices=("ddqn", "ddqnper"))
    ap.add_argument("--rewards", nargs="+", default=[config.DDQN_REWARD], choices=("baseline", "perish"))
    ap.add_argument("--profile", default="main", choices=("main", "sanity", "smoke"))
    ap.add_argument("--parallel", type=int, default=2, help="maximum runs at once")
    ap.add_argument("--allow-dirty", action="store_true", help="allow main runs from uncommitted code")
    ap.add_argument("--overwrite", action="store_true", help="restart runs that exist but did not finish")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dirty = git_state()["dirty"]
    if args.profile == "main" and dirty and not args.allow_dirty and not args.dry_run:
        sys.exit("uncommitted changes in src/ or the team files: commit first (invariant 12) or --allow-dirty")
    # order: arm-major within each env and seed, so uniform and PER of a seed run side by side
    jobs = []
    for env, reward, seed, arm in itertools.product(args.envs, args.rewards, args.seeds, args.arms):
        settings = DDQNSettings.for_profile(args.profile, per=(arm == "ddqnper"))
        rid = run_id(arm, env, reward, seed, args.profile)
        state = "done" if finished(rid) else "queued"
        if state == "queued" and (config.RUNS_DIR / rid).exists() and not args.overwrite:
            state = "exists"  # started before and not finished: needs --overwrite to restart
        cmd = [sys.executable, "-m", "vgc.ddqn.train", "--env", env, "--seed", str(seed), "--profile", args.profile,
               "--reward", reward]
        if arm == "ddqnper":
            cmd.append("--per")
        if args.overwrite:
            cmd.append("--overwrite")
        jobs.append(dict(run_id=rid, cmd=cmd, state=state, footprint_gb=round(footprint_gb(settings), 2)))
    print(f"MemAvailable {mem_available_gb():.1f} GB, git dirty={dirty}, parallel={args.parallel}")
    for j in jobs:
        print(f"  {j['run_id']:32s} {j['state']:7s} ~{j['footprint_gb']} GB")
    if args.dry_run:
        return
    write_status(jobs)
    running = []
    while any(j["state"] in ("queued", "running") for j in jobs):
        for j in list(running):
            rc = j["proc"].poll()
            if rc is not None:
                j.update(state="ok" if rc == 0 else "failed", returncode=rc, ended=time.strftime("%H:%M:%S"))
                j["log"].close()
                running.remove(j)
                print(f"[{time.strftime('%H:%M:%S')}] {j['run_id']} {j['state']} (rc {rc})", flush=True)
                write_status(jobs)
        queued = [j for j in jobs if j["state"] == "queued"]
        if queued and len(running) < args.parallel:
            j = queued[0]
            avail = mem_available_gb()
            if avail >= j["footprint_gb"] + MARGIN_GB:
                BATCH_DIR.mkdir(parents=True, exist_ok=True)
                j["log"] = open(BATCH_DIR / f"{j['run_id']}.log", "w")
                j["proc"] = subprocess.Popen(j["cmd"], stdout=j["log"], stderr=subprocess.STDOUT, cwd=config.ROOT,
                                             start_new_session=True)
                j.update(state="running", pid=j["proc"].pid, started=time.strftime("%H:%M:%S"))
                running.append(j)
                print(f"[{time.strftime('%H:%M:%S')}] started {j['run_id']} (pid {j['pid']}, "
                      f"MemAvailable {avail:.1f} GB)", flush=True)
                write_status(jobs)
                time.sleep(60)  # let it allocate before measuring memory for the next one
                continue
            print(f"[{time.strftime('%H:%M:%S')}] waiting for memory: {avail:.1f} GB available, "
                  f"{j['run_id']} needs {j['footprint_gb'] + MARGIN_GB:.1f} GB", flush=True)
        time.sleep(POLL_S)
    print("batch done:", {j["run_id"]: j["state"] for j in jobs})


if __name__ == "__main__":
    main()
