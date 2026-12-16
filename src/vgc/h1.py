"""H1 (context.md Section 7.1): scripted Perish pilot vs scripted attack pilot, in Env A and Env B.

For each opponent agent, environment and pilot: n battles per opponent team over all 10 teams
(stratified, fixed order), the pilot as a poke-env player against that agent. With several agents (an
opponent pool), each agent is run separately and the rows with opponent "pool" combine them (equal
battles per agent, i.e. the pool's equal weights). Writes
    results/h1_battles.csv   one row per battle
    results/h1.csv           per (env, pilot, team) and per (env, pilot) pooled ("all")
    figures/h1.png           grouped bars (Env A, Env B) x (perish, attack) with Wilson intervals
and prints the gate decision (perish > attack in A and attack > perish in B, non-overlapping intervals).

    python -m vgc.h1                                   # config.OPPONENT (the pool), 100 per team
    python -m vgc.h1 --opponents heuristic --n-per-team 100
    python -m vgc.h1 --n-per-team 10 --envs A --suffix smoke       # quick check
    python -m vgc.h1 --n-per-team 5 --save-logs                    # also keep every battle's full log:
                                    # results/h1_logs/<label>/<env>_<pilot>_<opponent>/ (view: scripts/replay.py)
"""

import argparse
import asyncio
import csv
import time

import numpy as np
import torch
from poke_env import AccountConfiguration

from vgc import battle_logs, config, mechanics, teamsheet
from vgc.metrics import wilson
from vgc.opponents import NAMES, make_opponent
from vgc.pilots import PILOTS, PilotPlayer
from vgc.teams import StratifiedOpponentTeambuilder, fixed_teampreview, parse_pool

BATTLE_FIELDS = ["env", "pilot", "opponent", "opp_team", "battle_tag", "outcome", "turns", "perish_song_used",
                 "perish_song_uses", "perish_faints", "our_perish_faints", "seq_completed", "perish_win",
                 "pilot_fallback", "song_landed"]
SUMMARY_FIELDS = ["env", "pilot", "opponent", "opp_team", "battles", "wins", "losses", "ties", "win_rate",
                  "wilson_low", "wilson_high", "mean_turns", "perish_song_uses_per_battle", "perish_use_rate",
                  "perish_faint_share_of_wins", "seq_completion_rate", "pilot_fallback_rate"]


def play(env_name, pilot_name, opponent, n_per_team, seed, concurrency, log_dir=None):
    """Run one (env, pilot) block; return per-battle rows."""
    team_ids = tuple(config.ENV_TEAM_FILES[env_name])
    pilot = PILOTS[pilot_name](epsilon=0.0, seed=seed)
    tag = f"h1{pilot_name[0]}{env_name}{opponent[:5]}"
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
        team=StratifiedOpponentTeambuilder(team_ids, n_per_team, pool=opponent), accept_open_team_sheet=True,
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
    if log_dir is not None:
        for i, battle in enumerate(us.battles.values(), start=1):
            battle_logs.save(battle, log_dir, i, meta=dict(phase="h1", opponent=opponent))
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


def gate(summary, opponent):
    """H1 holds if perish > attack in A and attack > perish in B, with non-overlapping Wilson intervals."""
    pooled = {(r["env"], r["pilot"]): r for r in summary if r["opp_team"] == "all" and r["opponent"] == opponent}
    verdict = {}
    for env, better, worse in (("A", "perish", "attack"), ("B", "attack", "perish")):
        if (env, better) in pooled and (env, worse) in pooled:
            verdict[env] = pooled[(env, better)]["wilson_low"] > pooled[(env, worse)]["wilson_high"]
    return verdict


def plot(summary, path, opponents):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(opponents), figsize=(4.6 * len(opponents), 3.6), sharey=True, squeeze=False)
    for ax, opponent in zip(axes[0], opponents):
        _plot_one(ax, summary, opponent)
    axes[0][0].set_ylabel("win rate (Wilson 95%)")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=150)
    tmp.replace(path)
    plt.close(fig)


def _plot_one(ax, summary, opponent):
    pooled = {(r["env"], r["pilot"]): r for r in summary if r["opp_team"] == "all" and r["opponent"] == opponent}
    envs = [e for e in config.ENVS if any(k[0] == e for k in pooled)]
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
    ax.set_xticks(range(len(envs)), [f"Env {e}\n({'favoured' if e == 'A' else 'countered'})" for e in envs])
    ax.set_ylim(0, 1)
    ax.set_title(f"vs {opponent}", fontsize=10)
    ax.legend(frameon=False, fontsize=8)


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
    ap.add_argument("--opponents", nargs="+", default=[n for n, _ in parse_pool(config.OPPONENT)], choices=NAMES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--suffix", default="", help="appended to output names, e.g. smoke")
    ap.add_argument("--save-logs", action="store_true", help="save every battle's full log (scripts/replay.py)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    label = "+".join(args.opponents)
    suffix = f"_{label}" + (f"_{args.suffix}" if args.suffix else "")
    rows, summary = [], []
    for env_name in args.envs:
        for pilot_name in args.pilots:
            keys = dict(env=env_name, pilot=pilot_name)
            block_all = []
            for opponent in args.opponents:
                t0 = time.time()
                log_dir = (config.RESULTS_DIR / "h1_logs" / suffix.lstrip("_") / f"{env_name}_{pilot_name}_{opponent}"
                           if args.save_logs else None)
                block = play(env_name, pilot_name, opponent, args.n_per_team, args.seed, args.concurrency, log_dir)
                block_all += block
                for tid in config.ENV_TEAM_FILES[env_name]:
                    summary.append(summarise([r for r in block if r["opp_team"] == tid], **keys, opponent=opponent,
                                             opp_team=tid))
                pooled = summarise(block, **keys, opponent=opponent, opp_team="all")
                summary.append(pooled)
                report(pooled, time.time() - t0)
            rows += block_all
            if len(args.opponents) > 1:
                for tid in config.ENV_TEAM_FILES[env_name]:
                    summary.append(summarise([r for r in block_all if r["opp_team"] == tid], **keys,
                                             opponent="pool", opp_team=tid))
                pooled = summarise(block_all, **keys, opponent="pool", opp_team="all")
                summary.append(pooled)
                report(pooled, 0)
    write_csv(config.RESULTS_DIR / f"h1_battles{suffix}.csv", rows, BATTLE_FIELDS)
    write_csv(config.RESULTS_DIR / f"h1{suffix}.csv", summary, SUMMARY_FIELDS)
    panels = list(args.opponents) + (["pool"] if len(args.opponents) > 1 else [])
    plot(summary, config.FIGURES_DIR / f"h1{suffix}.png", panels)
    for opponent in panels:
        verdict = gate(summary, opponent)
        print(f"H1 gate vs {opponent}:", {e: ("holds" if v else "fails") for e, v in verdict.items()})


def report(r, seconds):
    print(f"{r['env']} {r['pilot']:6s} vs {r['opponent']:8s}: win {r['win_rate']:.3f} "
          f"[{r['wilson_low']:.3f}, {r['wilson_high']:.3f}] n={r['battles']} "
          f"song/battle {r['perish_song_uses_per_battle']:.2f} seq {r['seq_completion_rate']:.2f} "
          f"fallback {r['pilot_fallback_rate']:.2f} ({seconds:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
