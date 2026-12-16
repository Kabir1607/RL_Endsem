"""Full battle logs: save the Showdown protocol of a battle, read it back, and turn it into a replay.

A saved log is the battle's Showdown protocol as our player received it (`battle._replay_data`, i.e. every
`|move|`, `|switch|`, `|-damage|`, ... line), gzipped, one file per battle:

    <dir>/<NNNNNN>_<battle-tag>.log.gz      first line ">battle-tag", then one protocol line per message
    <dir>/index.csv                         one row per saved battle: file, outcome, opponent team/agent, ...

Interface-only lines (the open-team-sheet buttons `|uhtml|`, `|deinit|`) are dropped. Our own Pokemon's HP
appears as exact values (we are p1's client), the opponent's as percentages, as in the live battle.

`scripts/replay.py` turns logs into Showdown replay pages (poke-env's replay template, the same page format as
replay.pokemonshowdown.com) and prints turn-by-turn digests.
"""

import csv
import gzip
import html
import re
from pathlib import Path

from poke_env.data.replay_template import REPLAY_TEMPLATE

from vgc import mechanics, teamsheet

DROP = {"uhtml", "uhtmlchange", "deinit", ""}
INDEX_FIELDS = ["file", "battle_tag", "phase", "step", "opp_team", "opponent", "outcome", "len_steps", "len_turns",
                "perish_song_uses", "perish_faints", "our_perish_faints", "seq_completed", "perish_win"]


def protocol_lines(battle):
    lines = []
    for msg in battle._replay_data:
        if len(msg) < 2 or msg[1] in DROP:
            continue
        lines.append("|".join(msg))
    return lines


def save(battle, directory, index, meta=None):
    """Write battle's log to directory/<index:06d>_<tag>.log.gz and append a row to directory/index.csv."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{index:06d}_{battle.battle_tag}.log.gz"
    text = f">{battle.battle_tag}\n" + "\n".join(protocol_lines(battle)) + "\n"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(text)
    row = dict(file=path.name, battle_tag=battle.battle_tag,
               outcome=1 if battle.won else (-1 if battle.lost else 0), len_turns=battle.turn)
    try:
        row["opp_team"] = teamsheet.identify_team(battle)
    except ValueError:
        pass
    row.update({k: v for k, v in mechanics.battle_style(battle).items() if k in INDEX_FIELDS})
    row.update({k: v for k, v in (meta or {}).items() if k in INDEX_FIELDS})
    index_path = directory / "index.csv"
    new = not index_path.exists()
    with open(index_path, "a", newline="") as f:
        w = csv.DictWriter(f, INDEX_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    return path


def read(path):
    """Log text from a saved .log.gz / .log file, or from a Showdown log pasted into a text file."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return f.read()


def _lines(text):
    return [line for line in text.splitlines() if line.startswith("|") or line.startswith(">")]


def battle_tag(text, default="battle"):
    first = text.lstrip().splitlines()[0] if text.strip() else ""
    return first[1:].strip() if first.startswith(">") else default


def players(text):
    names = {}
    for line in _lines(text):
        parts = line.split("|")
        if len(parts) > 3 and parts[1] == "player" and parts[3]:
            names[parts[2]] = parts[3]
    return names.get("p1", "p1"), names.get("p2", "p2")


def to_html(text):
    """A Showdown replay page for a log (loads Showdown's replay player from play.pokemonshowdown.com)."""
    tag = battle_tag(text)
    p1, p2 = players(text)
    body = "\n".join(line for line in _lines(text) if not line.startswith(">"))
    page = REPLAY_TEMPLATE.replace("{BATTLE_TAG}", html.escape(tag))
    page = page.replace("{PLAYER_USERNAME}", html.escape(p1)).replace("{OPPONENT_USERNAME}", html.escape(p2))
    # the log sits inside <script type="text/plain">: only a literal "</script" could break out of it
    return page.replace("{REPLAY_LOG}", f">{tag}\n" + re.sub(r"</(script)", r"<\\/\1", body, flags=re.I))


_SHOWN = {"move", "switch", "drag", "faint", "-damage", "-heal", "-start", "-end", "-fail", "-miss", "-crit",
          "-supereffective", "-resisted", "-immune", "-activate", "-singleturn", "-status", "-curestatus", "-boost",
          "-unboost", "-weather", "-fieldstart", "-fieldend", "-sidestart", "-sideend", "-ability", "-item",
          "-enditem", "cant", "win", "tie", "turn"}


def digest(text):
    """Readable turn-by-turn text of a log (no HTML needed)."""
    out = []
    p1, p2 = players(text)
    out.append(f"{battle_tag(text)}: p1 = {p1} (us), p2 = {p2}")
    for line in _lines(text):
        parts = line.split("|")[1:]
        if not parts or parts[0] not in _SHOWN:
            continue
        kind, args = parts[0], [a for a in parts[1:] if a]
        if kind == "turn":
            out.append(f"\n=== Turn {args[0]} ===")
        elif kind == "move":
            target = f" -> {args[2]}" if len(args) > 2 and args[2] != args[0] and not args[2].startswith("[") else ""
            extra = " ".join(a for a in args[3:] if a.startswith("["))
            out.append(f"  {args[0]} uses {args[1]}{target} {extra}".rstrip())
        elif kind in ("switch", "drag"):
            out.append(f"  {args[0].split(': ')[0]} sends out {args[1].split(',')[0]} ({args[2] if len(args) > 2 else ''})")
        elif kind == "faint":
            out.append(f"  ** {args[0]} faints")
        elif kind in ("win", "tie"):
            out.append(f"\nResult: {'tie' if kind == 'tie' else args[0] + ' wins'}")
        else:
            out.append(f"    {kind.lstrip('-')}: {' | '.join(args)}")
    return "\n".join(out)
