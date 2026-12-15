"""Observation = VGC-Bench's observation with the Perish-study additions (context.md Section 5).

VGC-Bench embeds 12 chunks (our battle.team, padded to 6; then the opponent's battle.opponent_team,
padded to 6), each [global | side | Pokemon] of vgcbench.CHUNK_LEN floats, with raw embedding ids at
fixed offsets. We append EXTRA_LEN floats to the end of every chunk, so the ids keep their offsets and
the Transformer sees our features as part of each Pokemon token:

    per Pokemon (zeros in padding chunks):
        perish counter one-hot {none, 3, 2, 1}  (a lingering PERISH0 on a live Pokemon counts as 1)
        trapped (cannot switch; mechanics.is_trapped)
        Protect used last turn (protect_counter > 0: a consecutive Protect may fail)
        active slot one-hot {bench, slot 1, slot 2}
    field (same in every chunk):
        Trick Room turns remaining / 5, Tailwind turns remaining ours / 4, theirs / 4, turn / 30 (clipped)

Rows follow the same dicts VGC-Bench iterates (battle.team in file order; battle.opponent_team in sheet
order, filled by open team sheets at team preview), so each addition sits in its own Pokemon's chunk.
VGC-Bench's own effect features cannot show perish counters (they are stored with value 0; NOTES.md).
"""

import numpy as np
from gymnasium.spaces import Box
from poke_env.battle import Field, SideCondition

from vgc import mechanics, vgcbench

POKEMON_EXTRA = ("perish_none", "perish_3", "perish_2", "perish_1", "trapped", "protect_last_turn",
                 "bench", "slot_1", "slot_2")
FIELD_EXTRA = ("trick_room_left", "tailwind_ours_left", "tailwind_theirs_left", "turn")
EXTRA_LEN = len(POKEMON_EXTRA) + len(FIELD_EXTRA)
CHUNK_LEN = vgcbench.CHUNK_LEN + EXTRA_LEN
OBS_LEN = vgcbench.N_CHUNKS * CHUNK_LEN
N_ROWS = vgcbench.N_CHUNKS // 2  # 6 per side

TRICK_ROOM_TURNS = 5
TAILWIND_TURNS = 4
TURN_SCALE = 30

OBSERVATION_SPACE = Box(low=-1.0, high=float(vgcbench.VOCAB_SIZES["moves"]), shape=(OBS_LEN,), dtype=np.float32)
# Offsets of our additions inside a chunk (tests check their bounds: all in [0, 1]).
EXTRA_SLICE = slice(vgcbench.CHUNK_LEN, CHUNK_LEN)


def _turns_left(start_turn, turn, duration):
    if start_turn is None:
        return 0.0
    return float(np.clip(duration - (turn - start_turn), 0, duration)) / duration


def field_features(battle):
    turn = battle.turn
    return np.array([
        _turns_left(battle.fields.get(Field.TRICK_ROOM), turn, TRICK_ROOM_TURNS),
        _turns_left(battle.side_conditions.get(SideCondition.TAILWIND), turn, TAILWIND_TURNS),
        _turns_left(battle.opponent_side_conditions.get(SideCondition.TAILWIND), turn, TAILWIND_TURNS),
        min(turn / TURN_SCALE, 1.0),
    ], dtype=np.float32)


def pokemon_features(mon, actives, trapped):
    out = np.zeros(len(POKEMON_EXTRA), dtype=np.float32)
    k = mechanics.perish_count(mon)
    out[{None: 0, 3: 1, 2: 2, 1: 3, 0: 3}[k]] = 1.0
    out[4] = float(trapped)
    out[5] = float(mon.protect_counter > 0 and not mon.fainted)
    slot = next((i for i, a in enumerate(actives) if a is mon), None)
    out[6 + (0 if slot is None else slot + 1)] = 1.0
    return out


def extra_features(battle):
    """(12, EXTRA_LEN) additions in VGC-Bench's chunk order."""
    extras = np.zeros((vgcbench.N_CHUNKS, EXTRA_LEN), dtype=np.float32)
    extras[:, len(POKEMON_EXTRA):] = field_features(battle)
    sides = ((battle.team, battle.active_pokemon, False), (battle.opponent_team, battle.opponent_active_pokemon, True))
    for s, (team, actives, opp) in enumerate(sides):
        for i, mon in enumerate(list(team.values())[:N_ROWS]):
            trapped = mechanics.is_trapped(mon, battle, opponent=opp)
            extras[s * N_ROWS + i, :len(POKEMON_EXTRA)] = pokemon_features(mon, actives, trapped)
    return extras


def embed(battle):
    """Fixed-length float32 observation (OBS_LEN,)."""
    base = vgcbench.embed_battle(battle, fake_rating=2000).reshape(vgcbench.N_CHUNKS, vgcbench.CHUNK_LEN)
    return np.concatenate([base, extra_features(battle)], axis=1).reshape(-1).astype(np.float32, copy=False)


def chunks(obs):
    """View an observation (or a batch) as (..., 12, CHUNK_LEN)."""
    return obs.reshape(*obs.shape[:-1], vgcbench.N_CHUNKS, CHUNK_LEN)
