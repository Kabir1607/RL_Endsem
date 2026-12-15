"""Head-to-head strength of candidate opponents against SimpleHeuristicsPlayer.

Each battle: the candidate and the reference each pilot a team drawn uniformly from the 20 environment
teams (Env A + Env B), all 4 brought in file order, open team sheets, our no-Tera format. Writes
results/opponent_ladder.csv (one row per candidate, Wilson 95% interval of the candidate's win rate).

    venv/bin/python scripts/opponent_ladder.py --n 200
    venv/bin/python scripts/opponent_ladder.py --candidates bc bcsp5 --n 100
"""

import argparse
import asyncio
import csv
import time

import torch
from poke_env import AccountConfiguration

from vgc import config
from vgc.metrics import wilson
from vgc.opponents import NAMES, make_opponent
from vgc.teams import RandomOpponentTeambuilder, fixed_teampreview


def player(name, role, seed, team_ids):
    p = make_opponent(
        name,
        account_configuration=AccountConfiguration(config.account_name(f"lad{name[:6]}", role), None),
        server_configuration=config.SERVER_CONFIGURATION,
        team=RandomOpponentTeambuilder(None, seed, team_ids),
        accept_open_team_sheet=True,
        max_concurrent_battles=8,
        log_level=int(__import__("os").environ.get("LADDER_LOG", 40)),
    )
    p.teampreview = fixed_teampreview
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", nargs="+", default=[n for n in NAMES if n != "heuristic"])
    ap.add_argument("--reference", default="heuristic")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "opponent_ladder.csv"))
    args = ap.parse_args()
    torch.set_num_threads(4)
    teams = tuple(config.TEAM_PATHS)
    rows = []
    for cand in args.candidates:
        t0 = time.time()
        a = player(cand, "agent", args.seed, teams)
        b = player(args.reference, "opp", args.seed + 1, teams)
        asyncio.run(a.battle_against(b, n_battles=args.n))
        battles = list(a.battles.values())
        wins = sum(bt.won is True for bt in battles)
        losses = sum(bt.lost is True for bt in battles)
        lo, hi = wilson(wins, len(battles))
        row = dict(candidate=cand, reference=args.reference, battles=len(battles), wins=wins, losses=losses,
                   ties=len(battles) - wins - losses, win_rate=wins / len(battles), wilson_low=lo, wilson_high=hi,
                   mean_turns=sum(bt.turn for bt in battles) / len(battles), wall_s=round(time.time() - t0, 1))
        print(row, flush=True)
        rows.append(row)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
