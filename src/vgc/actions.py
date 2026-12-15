"""Per-slot action indices of poke-env's DoublesEnv (gen 9, 107 per slot) and the joint-legality rule.

Index layout (doubles_env.py): 0 pass; 1-6 switch to list(battle.team.values())[i - 1];
7 + 5 * m + (t + 2) use move m of list(active.moves.values())[:4] at Showdown target t in -2..2
(1, 2 = opponents; -1, -2 = our slots; 0 = no target); 27-106 the same with mega/z/dynamax/tera.

Per-slot masks cannot express joint constraints. Slot 2's legal set is restricted given slot 1's action
exactly as VGC-Bench's MaskedActorCriticPolicy._update_mask does it (no double switch to the same
Pokemon; no pass after a voluntary pass; at most one gimmick per type). Agents that pick slots
independently (DDQN, epsilon-random actions) are made legal by resolve_joint, whose firings are counted.
"""

import numpy as np

from vgc import config

ACT_LEN = config.ACT_LEN


SWITCH_RANGE = range(1, 7)


def move_action(move_index, target):
    return 7 + 5 * move_index + target + 2


def is_switch(a):
    return 1 <= a <= 6


def is_move(a):
    return 7 <= a < ACT_LEN


def move_index(a):
    return (a - 7) % 20 // 5


def move_target(a):
    return (a - 7) % 5 - 2


def split(mask):
    """(214,) mask -> (2, 107) bool."""
    return np.asarray(mask, dtype=bool).reshape(2, ACT_LEN)


def slot2_mask(mask2, a1):
    """Slot-2 legality given slot 1 chose a1. mask2: (2, 107) bool. Returns (107,) bool."""
    m1, m = mask2[0], mask2[1].copy()
    if a1 == 0 and not (m1[0] and m1.sum() == 1):  # slot 1 passed voluntarily
        m[0] = False
    if is_switch(a1):
        m[a1] = False
    for lo, hi in ((27, 47), (47, 67), (67, 87), (87, 107)):  # one gimmick of each type per turn
        if lo <= a1 < hi:
            m[lo:hi] = False
    return m


def fallback(m):
    """Deterministic replacement: first legal move (move order, then target order), else first legal index."""
    moves = np.flatnonzero(m[7:27])
    if len(moves):
        return int(moves[0] + 7)
    legal = np.flatnonzero(m)
    return int(legal[0]) if len(legal) else 0


def resolve_joint(action, mask):
    """Make a per-slot-legal joint action legal jointly. Returns (action int64 (2,), fired: bool)."""
    a1, a2 = int(action[0]), int(action[1])
    mask2 = split(mask)
    if not mask2[0, a1] or not mask2[1, a2]:
        raise ValueError(f"action {action} is not legal per slot: legal {np.flatnonzero(mask2[0])}, "
                         f"{np.flatnonzero(mask2[1])}")
    m = slot2_mask(mask2, a1)
    if m[a2]:
        return np.array([a1, a2], dtype=np.int64), False
    return np.array([a1, fallback(m)], dtype=np.int64), True


def random_legal(mask, rng):
    """Uniform random legal joint action (slot 1 uniform, slot 2 uniform given slot 1)."""
    mask2 = split(mask)
    a1 = int(rng.choice(np.flatnonzero(mask2[0])))
    m = slot2_mask(mask2, a1)
    legal = np.flatnonzero(m)
    a2 = int(rng.choice(legal)) if len(legal) else fallback(mask2[1])
    return np.array([a1, a2], dtype=np.int64)
