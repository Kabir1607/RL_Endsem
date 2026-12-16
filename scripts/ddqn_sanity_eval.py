"""DDQN sanity check, part 2 (context.md 8.3): the trained agent must clearly beat a random legal player and a
max-base-power player. Evaluates the untrained (step 0) and the final checkpoint of a run greedily against
`random` and `maxbp`, stratified over the environment's held-out teams, and prints the verdict:

    pass  <=>  for both opponents, final Wilson low > 0.5 and final Wilson low > step-0 Wilson high

    venv/bin/python scripts/ddqn_sanity_eval.py runs/ddqn_A_baseline_s0_sanity --n 150
Writes <run>/sanity_eval.csv.
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from vgc.ddqn.policy import load_policy
from vgc.evaluate import evaluate, make_eval_env


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--n", type=int, default=150, help="battles per (checkpoint, opponent); multiple of 3")
    ap.add_argument("--opponents", nargs="+", default=["random", "maxbp"])
    args = ap.parse_args()
    cfg = json.loads((args.run_dir / "run_config.json").read_text())
    env_name, seed = cfg["env"], cfg["seed"]
    ckpts = sorted((args.run_dir / "ckpt").glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    first, last = ckpts[0], ckpts[-1]
    torch.set_num_threads(4)
    rows = []
    for opponent in args.opponents:
        env = make_eval_env(env_name, seed, arm="sanity", opponent=opponent)
        for ckpt in (first, last):
            s = evaluate(load_policy(ckpt), env=env, n=args.n)
            rows.append(dict(opponent=opponent, checkpoint=ckpt.stem, eval_n=s["eval_n"], wins=s["wins"],
                             win_rate=s["win_rate"], wilson_low=s["wilson_low"], wilson_high=s["wilson_high"],
                             perish_use_rate=s["perish_use_rate"]))
            print(f"{opponent:7s} {ckpt.stem:12s} win {s['win_rate']:.3f} [{s['wilson_low']:.3f}, "
                  f"{s['wilson_high']:.3f}] n={s['eval_n']} perish use {s['perish_use_rate']:.2f}", flush=True)
        env.close()
    with open(args.run_dir / "sanity_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    verdict = {}
    for opponent in args.opponents:
        start, end = [r for r in rows if r["opponent"] == opponent]
        verdict[opponent] = end["wilson_low"] > 0.5 and end["wilson_low"] > start["wilson_high"]
    print("sanity check:", {k: ("pass" if v else "FAIL") for k, v in verdict.items()},
          "->", "PASS" if all(verdict.values()) else "FAIL")


if __name__ == "__main__":
    main()
