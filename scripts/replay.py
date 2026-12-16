"""Watch a stored battle: turn saved battle logs into Showdown replay pages (and/or a turn-by-turn digest).

Give it what we store (src/vgc/battle_logs.py): a .log.gz file, a folder of them, or a battle tag. A plain-text
Showdown log (copied from a battle's "Download" / a replay's log) works too.

    # one battle: writes runs/.../000017_battle-...log.html and opens it in the browser
    venv/bin/python scripts/replay.py runs/ddqn_A_perish_s0/battle_logs/final/000017_battle-gen9vgc2025reginotera-812.log.gz --open
    # by battle tag (searched under runs/ and results/)
    venv/bin/python scripts/replay.py battle-gen9vgc2025reginotera-812 --open
    # a whole folder, only the wins that involved a perish knock-out, first 5, as pages in /tmp/replays
    venv/bin/python scripts/replay.py runs/ddqn_A_perish_s0/battle_logs/final --wins --perish-ko --limit 5 --out /tmp/replays
    # just read it in the terminal
    venv/bin/python scripts/replay.py battle-gen9vgc2025reginotera-812 --text

The pages are standard Showdown replays: the log stays in the local HTML file, but the page loads Showdown's
replay player and sprites from play.pokemonshowdown.com, so viewing needs an internet connection. Use --text
offline.
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from vgc import battle_logs, config

SEARCH_ROOTS = (config.RUNS_DIR, config.RESULTS_DIR)
SUFFIXES = (".log.gz", ".log", ".txt")


def is_log(p):
    return p.is_file() and p.name.endswith(SUFFIXES) and not p.name.endswith(".html")


def index_rows(folder):
    path = folder / "index.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {r["file"]: r for r in csv.DictReader(f)}


def find(arg):
    """Paths of the logs an argument names: a file, a folder, or a battle tag."""
    p = Path(arg)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(q for q in p.iterdir() if is_log(q))
    matches = [q for root in SEARCH_ROOTS if root.exists() for q in root.rglob(f"*{arg}*") if is_log(q)]
    if not matches:
        sys.exit(f"no stored log matches {arg!r} (searched {', '.join(map(str, SEARCH_ROOTS))})")
    return sorted(matches)


def keep(path, args):
    """Filter with the folder's index.csv (outcome, perish knock-outs, opponent team/agent)."""
    if not (args.wins or args.losses or args.perish_ko or args.team or args.opponent):
        return True
    row = index_rows(path.parent).get(path.name)
    if row is None:
        return False
    if args.wins and row["outcome"] != "1":
        return False
    if args.losses and row["outcome"] != "-1":
        return False
    if args.perish_ko and int(row.get("perish_faints") or 0) < 1:
        return False
    if args.team and row.get("opp_team") != args.team:
        return False
    if args.opponent and row.get("opponent") != args.opponent:
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="log file(s), folder(s) of logs, or battle tag(s)")
    ap.add_argument("--out", type=Path, default=None, help="folder for the .html pages (default: next to each log)")
    ap.add_argument("--open", action="store_true", help="open the page(s) in the default browser")
    ap.add_argument("--text", action="store_true", help="print a turn-by-turn digest instead of writing pages")
    ap.add_argument("--wins", action="store_true")
    ap.add_argument("--losses", action="store_true")
    ap.add_argument("--perish-ko", action="store_true", help="only battles where an opponent fainted to the count")
    ap.add_argument("--team", default=None, help="only battles against this opponent team, e.g. A08")
    ap.add_argument("--opponent", default=None, help="only battles against this opponent agent, e.g. bcsp70")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    paths = [p for arg in args.logs for p in find(arg) if keep(p, args)][:args.limit]
    if not paths:
        sys.exit("no logs left after filtering")
    for path in paths:
        text = battle_logs.read(path)
        if args.text:
            print(battle_logs.digest(text), end="\n\n")
            continue
        name = path.name
        for suffix in SUFFIXES:
            name = name.removesuffix(suffix)
        out_dir = args.out or path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        page = out_dir / f"{name}.html"
        page.write_text(battle_logs.to_html(text), encoding="utf-8")
        print(page)
        if args.open:
            subprocess.Popen(["xdg-open", str(page)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
