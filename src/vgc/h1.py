"""H1 (context.md Section 7.1): scripted Perish pilot vs scripted attack pilot, in Env A and Env B.

For each environment and pilot: n battles per opponent team over all 10 teams (stratified, fixed order),
the pilot as a poke-env player against `--opponent`. Writes
    results/h1_battles.csv   one row per battle
    results/h1.csv           per (env, pilot, team) and per (env, pilot) pooled ("all")
    figures/h1.png           grouped bars (Env A, Env B) x (perish, attack) with Wilson intervals
and prints the gate decision (perish > attack in A and attack > perish in B, non-overlapping intervals).

    python -m vgc.h1 --n-per-team 100 --opponent heuristic
    python -m vgc.h1 --n-per-team 10 --envs A --suffix smoke       # quick check
"""

import argparse
import asyncio
import csv
import time

import numpy as np
import torch
from poke_env import AccountConfiguration

from vgc import config, mechanics, teamsheet
from vgc.metrics import wilson
from vgc.opponents import NAMES, make_opponent
from vgc.pilots import PILOTS, PilotPlayer
from vgc.teams import StratifiedOpponentTeambuilder, fixed_teampreview

BATTLE_FIELDS = ["env", "pilot", "opponent", "opp_team", "battle_tag", "outcome", "turns", "perish_song_used",
                 "perish_song_uses", "perish_faints", "our_perish_faints", "seq_completed", "perish_win",
                 "pilot_fallback", "song_landed"]
SUMMARY_FIELDS = ["env", "pilot", "opponent", "opp_team", "battles", "wins", "losses", "ties", "win_rate",
                  "wilson_low", "wilson_high", "mean_turns", "perish_song_uses_per_battle", "perish_use_rate",
                  "perish_faint_share_of_wins", "seq_completion_rate", "pilot_fallback_rate"]


def play(env_name, pilot_name, opponent, n_per_team, seed, concurrency):
    """Run one (env, pilot) block; return per-battle rows."""
    team_ids = tuple(config.ENV_TEAM_FILES[env_name])
    pilot = PILOTS[pilot_name](epsilon=0.0, seed=seed)
    tag = f"h1{pilot_name[0]}{env_name}"
    us = PilotPlayer(
        pilot,
        account_configuration=AccountConfiguration(config.account_name(tag, "agent"), None),
        battle_format=config.BATTLE_FORMAT, server_configuration=config.SERVER_CONFIGURATION,
        team=teamsheet.read_team(config.OUR_TEAM_FILE), accept_open_team_sheet=True,
        max_concurrent_battles=concurrency, log_level=40)
    opp = make_opponent(
        opponent,
        account_configuration=AccountConfiguration(config.account_name(tag, "opp"), None),
        server_configuration=config.SERVER_CONFIGURATION,
        team=StratifiedOpponentTeambuilder(team_ids, n_per_team), accept_open_team_sheet=True,
        max_concurrent_battles=concurrency, log_level=40)
    opp.teampreview = fixed_teampreview
    fallback_tags, landed_tags = set(), set()
    original_forget = pilot.forget

    def forget(battle_tag):  # read the pilot's per-battle state before it is dropped
        state = pilot._state.get(battle_tag, {})
        if state.get("fallback"):
            fallback_tags.add(battle_tag)
        if state.get("song_landed"):
            landed_tags.add(battle_tag)
        original_forget(battle_tag)

    pilot.forget = forget
    asyncio.run(us.battle_against(opp, n_battles=n_per_team * len(team_ids)))
    rows = []
    for battle in us.battles.values():
        style = mechanics.battle_style(battle)
        rows.append(dict(
            env=env_name, pilot=pilot_name, opponent=opponent, opp_team=teamsheet.identify_team(battle),
            battle_tag=battle.battle_tag, outcome=1 if battle.won else (-1 if battle.lost else 0), turns=battle.turn,
            perish_song_used=style["perish_song_used"], perish_song_uses=style["perish_song_uses"],
            perish_faints=style["perish_faints"], our_perish_faints=style["our_perish_faints"],
            seq_completed=style["seq_completed"], perish_win=style["perish_win"],
            pilot_fallback=int(battle.battle_tag in fallback_tags),
            song_landed=int(battle.battle_tag in landed_tags)))
    counts = {t: sum(r["opp_team"] == t for r in rows) for t in team_ids}
    if len(set(counts.values())) != 1:
        raise RuntimeError(f"H1 block not stratified: {counts}")
    return rows


def summarise(rows, **keys):
    n = len(rows)
    outcomes = np.array([r["outcome"] for r in rows])
    wins, losses = int((outcomes == 1).sum()), int((outcomes == -1).sum())
    lo, hi = wilson(wins, n)
    uses = sum(r["perish_song_uses"] for r in rows)
    return dict(
        **keys, battles=n, wins=wins, losses=losses, ties=n - wins - losses, win_rate=wins / n,
        wilson_low=lo, wilson_high=hi, mean_turns=float(np.mean([r["turns"] for r in rows])),
        perish_song_uses_per_battle=uses / n,
        perish_use_rate=float(np.mean([r["perish_song_used"] for r in rows])),
        perish_faint_share_of_wins=(sum(r["perish_win"] for r in rows) / wins) if wins else float("nan"),
        seq_completion_rate=(sum(r["seq_completed"] for r in rows) / uses) if uses else float("nan"),
        pilot_fallback_rate=float(np.mean([r["pilot_fallback"] for r in rows])),
    )


def gate(summary):
    """H1 holds if perish > attack in A and attack > perish in B, with non-overlapping Wilson intervals."""
    pooled = {(r["env"], r["pilot"]): r for r in summary if r["opp_team"] == "all"}
    verdict = {}
    for env, better, worse in (("A", "perish", "attack"), ("B", "attack", "perish")):
        if (env, better) in pooled and (env, worse) in pooled:
            verdict[env] = pooled[(env, better)]["wilson_low"] > pooled[(env, worse)]["wilson_high"]
    return verdict


def plot(summary, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pooled = {(r["env"], r["pilot"]): r for r in summary if r["opp_team"] == "all"}
    envs = [e for e in config.ENVS if any(k[0] == e for k in pooled)]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    width = 0.36
    colors = {"perish": "#7b4fa0", "attack": "#d0782a"}
    for j, pilot in enumerate(("perish", "attack")):
        xs, ys, err = [], [], [[], []]
        for i, env in enumerate(envs):
            r = pooled.get((env, pilot))
            if r is None:
                continue
            xs.append(i + (j - 0.5) * width)
            ys.append(r["win_rate"])
            err[0].append(r["win_rate"] - r["wilson_low"])
            err[1].append(r["wilson_high"] - r["win_rate"])
        ax.bar(xs, ys, width, yerr=err, capsize=4, color=colors[pilot], label=f"{pilot} pilot")
    ax.set_xticks(range(len(envs)), [f"Env {e}\n({'Perish favoured' if e == 'A' else 'Perish countered'})" for e in envs])
    ax.set_ylim(0, 1)
    ax.set_ylabel("win rate (Wilson 95%)")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=150)
    tmp.replace(path)
    plt.close(fig)


def write_csv(path, rows, fields):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-team", type=int, default=config.H1_BATTLES_PER_TEAM)
    ap.add_argument("--envs", nargs="+", default=list(config.ENVS))
    ap.add_argument("--pilots", nargs="+", default=["perish", "attack"])
    ap.add_argument("--opponent", default=config.OPPONENT, choices=NAMES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--suffix", default="", help="appended to output names, e.g. smoke")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    suffix = f"_{args.opponent}" + (f"_{args.suffix}" if args.suffix else "")
    rows, summary = [], []
    for env_name in args.envs:
        for pilot_name in args.pilots:
            t0 = time.time()
            block = play(env_name, pilot_name, args.opponent, args.n_per_team, args.seed, args.concurrency)
            rows += block
            keys = dict(env=env_name, pilot=pilot_name, opponent=args.opponent)
            for tid in config.ENV_TEAM_FILES[env_name]:
                summary.append(summarise([r for r in block if r["opp_team"] == tid], **keys, opp_team=tid))
            pooled = summarise(block, **keys, opp_team="all")
            summary.append(pooled)
            print(f"{env_name} {pilot_name:6s} vs {args.opponent}: win {pooled['win_rate']:.3f} "
                  f"[{pooled['wilson_low']:.3f}, {pooled['wilson_high']:.3f}] n={pooled['battles']} "
                  f"song/battle {pooled['perish_song_uses_per_battle']:.2f} "
                  f"seq {pooled['seq_completion_rate']:.2f} fallback {pooled['pilot_fallback_rate']:.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    write_csv(config.RESULTS_DIR / f"h1_battles{suffix}.csv", rows, BATTLE_FIELDS)
    write_csv(config.RESULTS_DIR / f"h1{suffix}.csv", summary, SUMMARY_FIELDS)
    plot(summary, config.FIGURES_DIR / f"h1{suffix}.png", f"H1: scripted pilots vs {args.opponent}")
    verdict = gate(summary)
    print("H1 gate:", {e: ("holds" if v else "fails") for e, v in verdict.items()})


if __name__ == "__main__":
    main()
