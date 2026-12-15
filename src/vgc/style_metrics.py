"""Style metrics (context.md Section 9), behind the function names the arms import.

This is the stand-in with the spec's definitions; Aarush's logger replaces it under the same names.
Every function takes a list of per-battle records: env info["battle_end"] dicts (or any dicts with the
same keys), built from the battle log by mechanics.battle_style.

    perish_use_rate      fraction of battles where our Gengar used Perish Song at least once
    perish_win_share     fraction of wins in which >= 1 opposing Pokemon fainted from a perish count
    seq_completion_rate  fraction of Perish Song uses after which >= 1 opponent fainted from that song's
                         count and none of our Pokemon did (our counted Pokemon got out in time)
    discovery_step       first evaluation step with perish_use_rate >= 0.5 for 2 evaluations in a row;
                         NaN ("never") otherwise
"""

import math

from vgc import config
from vgc.metrics import first_sustained_step


def perish_use_rate(battles):
    return sum(b["perish_song_used"] for b in battles) / len(battles) if battles else math.nan


def perish_win_share(battles):
    wins = [b for b in battles if b["outcome"] == 1]
    return sum(b["perish_win"] for b in wins) / len(wins) if wins else math.nan


def seq_completion_rate(battles):
    uses = sum(b["perish_song_uses"] for b in battles)
    return sum(b["seq_completed"] for b in battles) / uses if uses else math.nan


def discovery_step(steps, use_rates, threshold=config.DISCOVERY_THRESHOLD,
                   consecutive=config.DISCOVERY_CONSECUTIVE):
    return first_sustained_step(steps, use_rates, threshold, consecutive)
