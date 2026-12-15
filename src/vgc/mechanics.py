"""Perish-Trap mechanics read from poke-env battle state and Showdown logs, defined once and shared by the
encoder, the reward potentials, the pilots and the style metrics.

Facts used here were checked in live battles (NOTES.md):
* poke-env adds a separate Effect PERISH3, PERISH2, PERISH1, PERISH0 each turn and never removes the
  older ones while the Pokemon stays in, so the current count is the lowest k present.
* Switching out clears all of them (Pokemon.switch_out clears effects).
* The log shows `|-start|<ident>|perish3|[silent]` right after `|move|<ident>|Perish Song|`, then
  `|-start|<ident>|perishK` at each end of turn, and `|faint|<ident>` right after `perish0`.
"""

from dataclasses import dataclass, field

from poke_env.battle import Effect, PokemonType

PERISH_EFFECTS = {Effect.PERISH3: 3, Effect.PERISH2: 2, Effect.PERISH1: 1, Effect.PERISH0: 0}
SHADOW_TAG = "shadowtag"


def perish_count(mon):
    """Current perish count k in {3, 2, 1, 0}, or None (no counter, fainted or no Pokemon)."""
    if mon is None or mon.fainted:
        return None
    ks = [k for e, k in PERISH_EFFECTS.items() if e in mon.effects]
    return min(ks) if ks else None


def has_shadow_tag(mon):
    return mon is not None and not mon.fainted and mon.ability == SHADOW_TAG


def is_trapped(mon, battle, opponent):
    """context.md 7.2: `mon` is active, the other side has an active Shadow Tag user, `mon` is not
    Ghost-type and does not itself have Shadow Tag. `opponent` says which side `mon` is on."""
    if mon is None or mon.fainted:
        return False
    own_actives = battle.opponent_active_pokemon if opponent else battle.active_pokemon
    other_actives = battle.active_pokemon if opponent else battle.opponent_active_pokemon
    if not any(a is mon for a in own_actives):
        return False
    if not any(has_shadow_tag(a) for a in other_actives):
        return False
    return PokemonType.GHOST not in mon.types and mon.ability != SHADOW_TAG


# ---------- log parsing ----------


def _mon_key(ident):
    """'p1a: Gothitelle' -> ('p1', 'Gothitelle'); slot letters change on switches, the name does not."""
    pos, name = ident.split(": ", 1)
    return pos[:2], name


@dataclass
class SongUse:
    turn: int
    counted: set = field(default_factory=set)  # mon keys that got perish3 from this song
    our_perish_faints: int = 0
    opp_perish_faints: int = 0
    escaped: set = field(default_factory=set)  # our counted mons that switched out before the count ended

    def completed(self):
        """Sequence completed: >= 1 opponent fainted from this song's count and none of ours did."""
        return self.opp_perish_faints >= 1 and self.our_perish_faints == 0


@dataclass
class PerishLog:
    songs: list  # SongUse, in order (ours only)
    opp_songs: int
    our_perish_faints: int
    opp_perish_faints: int

    @property
    def song_uses(self):
        return len(self.songs)

    def completed_sequences(self):
        return sum(s.completed() for s in self.songs)


def parse_perish_log(battle):
    """Perish events of a battle from battle._replay_data (every protocol line poke-env received)."""
    us = battle.player_role  # 'p1' or 'p2'
    songs, opp_songs = [], 0
    current = None  # song whose silent perish3 lines are being read
    counted_by = {}  # mon key -> SongUse that last gave it a counter
    pending0 = set()  # mon keys that just reached perish0
    our_pf = opp_pf = 0
    occupant = {}  # 'p1a' -> mon key
    turn = 0
    for msg in battle._replay_data:
        if len(msg) < 2:
            continue
        kind = msg[1]
        if kind == "turn":
            turn = int(msg[2])
            current = None
        elif kind == "move" and len(msg) > 3:
            current = None
            if msg[3] == "Perish Song":
                side, _ = _mon_key(msg[2])
                if side == us:
                    current = SongUse(turn=turn)
                    songs.append(current)
                else:
                    opp_songs += 1
        elif kind == "-start" and len(msg) > 3 and msg[3].startswith("perish"):
            key = _mon_key(msg[2])
            k = int(msg[3][len("perish"):])
            if k == 3 and "[silent]" in msg[4:] and current is not None:
                current.counted.add(key)
                counted_by[key] = current
            elif k == 0:
                pending0.add(key)
        elif kind in ("switch", "drag") and len(msg) > 2:
            slot = msg[2].split(":", 1)[0]
            leaving = occupant.get(slot)
            if leaving is not None and leaving in counted_by:
                song = counted_by.pop(leaving)
                if leaving[0] == us:
                    song.escaped.add(leaving)
            pending0.discard(leaving)
            occupant[slot] = _mon_key(msg[2])
        elif kind == "faint" and len(msg) > 2:
            key = _mon_key(msg[2])
            if key in pending0:
                pending0.discard(key)
                song = counted_by.pop(key, None)
                if key[0] == us:
                    our_pf += 1
                    if song is not None:
                        song.our_perish_faints += 1
                else:
                    opp_pf += 1
                    if song is not None:
                        song.opp_perish_faints += 1
            else:
                counted_by.pop(key, None)
    return PerishLog(songs=songs, opp_songs=opp_songs, our_perish_faints=our_pf, opp_perish_faints=opp_pf)


def battle_style(battle):
    """Per-battle style record (inputs of style_metrics): from the log, our side's point of view."""
    log = parse_perish_log(battle)
    return dict(
        perish_song_used=int(log.song_uses > 0),
        perish_song_uses=log.song_uses,
        perish_faints=log.opp_perish_faints,
        our_perish_faints=log.our_perish_faints,
        seq_completed=log.completed_sequences(),
        won=int(bool(battle.won)),
        perish_win=int(bool(battle.won) and log.opp_perish_faints >= 1),
    )
