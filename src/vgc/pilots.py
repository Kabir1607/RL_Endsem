"""Scripted pilots of our team (context.md Section 6). AttackPilot and PerishPilot are identical except
for the Perish line: both call the same attack_choice and forced_switch rules.

A pilot maps a DoubleBattle to a joint action in the env's action space (actions.py). It runs
* inside the shared env: policy = pilot.as_policy(env), then policy(obs, mask) -> actions;
* as a poke-env player on the server: PilotPlayer(pilot, ...), used by H1.

Demonstrator mode (6.4): with probability epsilon per slot per request the scripted action is replaced
by a uniformly random legal action (slot 2 drawn given slot 1). last_action_indices holds the joint
action of the latest request, for logging (observation, action, mask) through the shared encoder.

Interpretation recorded in NOTES.md: "Incineroar uses Fake Out on turn 1" is applied on Incineroar's
first turn on the field (it never leads, and Fake Out only works on a Pokemon's first turn).
"""

import numpy as np
from poke_env.battle import MoveCategory, Target
from poke_env.data.normalize import to_id_str
from poke_env.environment import DoublesEnv
from poke_env.player import Player

from vgc import actions, config, mechanics, teamsheet

SPREAD_TARGETS = (Target.ALL_ADJACENT_FOES, Target.ALL_ADJACENT)
SPREAD_FACTOR = 0.75
STAB = 1.5
BENCH_ESCAPE_ORDER = (config.INCINEROAR, config.AMOONGUSS)


# ---------- shared rules ----------


def _move_at(mon, a):
    moves = list(mon.moves.values())[:4]
    i = actions.move_index(a)
    return moves[i] if i < len(moves) else None


def _foe(battle, target):
    if target not in (1, 2):
        return None
    mon = battle.opponent_active_pokemon[target - 1]
    return None if mon is None or mon.fainted else mon


def damage_score(battle, mon, move, target):
    """base_power x STAB x type effectiveness x accuracy; spread moves 0.75 per foe, summed."""
    if move.category == MoveCategory.STATUS or not move.base_power:
        return None
    base = move.base_power * (STAB if move.type in mon.types else 1.0) * move.accuracy
    if move.target in SPREAD_TARGETS:
        foes = [f for f in battle.opponent_active_pokemon if f is not None and not f.fainted]
        return sum(base * f.damage_multiplier(move) * SPREAD_FACTOR for f in foes) if foes else None
    foe = _foe(battle, target)
    return None if foe is None else base * foe.damage_multiplier(move)


def _sheet_attack(battle, foe):
    """Attack stat of an opposing Pokemon from its open team sheet."""
    tid = teamsheet.identify_team(battle)
    species = to_id_str(foe.species)
    return next(m.stats[1] for m in teamsheet.OPP_SHEETS[tid] if m.species == species)


def attack_choice(battle, slot, legal):
    """Attack rule (6.1) for one slot. legal: (107,) bool. Returns an action index."""
    mon = battle.active_pokemon[slot]
    if mon is None:
        return forced_switch_choice(battle, legal)
    if to_id_str(mon.species) == config.INCINEROAR and mon.first_turn:
        fake_out = [a for a in np.flatnonzero(legal[7:27]) + 7 if (m := _move_at(mon, a)) and m.id == "fakeout"]
        foes = [(t, _foe(battle, t)) for t in (1, 2)]
        foes = [(t, f) for t, f in foes if f is not None]
        if fake_out and foes:
            t_best = max(foes, key=lambda tf: (_sheet_attack(battle, tf[1]), -tf[0]))[0]
            for a in fake_out:
                if actions.move_target(a) == t_best:
                    return int(a)
    best, best_score = None, -1.0
    for a in np.flatnonzero(legal[7:27]) + 7:  # index order = move order, then target order
        move = _move_at(mon, a)
        if move is None or move.id == "perishsong":
            continue
        score = damage_score(battle, mon, move, actions.move_target(a))
        if score is not None and score > best_score:
            best, best_score = int(a), score
    if best is not None:
        return best
    return _no_damage_fallback(mon, legal)


NEVER_IN_ATTACK_RULE = ("protect", "perishsong")


def _no_damage_fallback(mon, legal):
    """Nothing damaging is legal (e.g. the only attack disabled by Cursed Body, or Taunt): the first legal
    move other than Protect / Perish Song (the attack rule never uses those), else pass, else a switch,
    else whatever is legal. Seen in practice: Gardevoir traces Gengar's Cursed Body and disables
    Gothitelle's Psychic, leaving Protect / Helping Hand / Trick Room."""
    for a in np.flatnonzero(legal[7:27]) + 7:
        move = _move_at(mon, a)
        if move is not None and move.id not in NEVER_IN_ATTACK_RULE:
            return int(a)
    if legal[0]:
        return 0
    switches = [a for a in actions.SWITCH_RANGE if legal[a]]
    if switches:
        return switches[0]
    return int(np.flatnonzero(legal)[0])


def forced_switch_choice(battle, legal, prefer=()):
    """First legal switch to a Pokemon in `prefer` order, then in file order; pass if none."""
    team = list(battle.team.values())
    switches = [a for a in actions.SWITCH_RANGE if legal[a]]
    for species in prefer:
        for a in switches:
            if to_id_str(team[a - 1].species) == species:
                return a
    if switches:
        return switches[0]
    return 0 if legal[0] else int(np.flatnonzero(legal)[0])


def _protect_action(mon, legal):
    for a in np.flatnonzero(legal[7:27]) + 7:
        move = _move_at(mon, a)
        if move is not None and move.id == "protect":
            return int(a)
    return None


# ---------- pilots ----------


class Pilot:
    """Base: per-battle state, epsilon replacement, joint legality."""

    name = "pilot"

    def __init__(self, epsilon=0.0, seed=0):
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.last_action_indices = None
        self._state = {}

    def forget(self, battle_tag):
        self._state.pop(battle_tag, None)

    def choose(self, battle, mask=None):
        """Joint action (int64 (2,)) for the current request of `battle`."""
        if mask is None:
            mask = np.array(DoublesEnv.get_action_mask(battle))
        mask2 = actions.split(mask)
        state = self._state.setdefault(battle.battle_tag, {})
        self.update_state(battle, state)
        a1 = self.slot_action(battle, 0, mask2[0], state, taken=())
        a1 = self._maybe_random(a1, mask2[0])
        legal2 = actions.slot2_mask(mask2, a1)
        if not legal2.any():
            legal2 = mask2[1]
        a2 = self.slot_action(battle, 1, legal2, state, taken=(a1,))
        a2 = self._maybe_random(a2, legal2)
        if not legal2[a2]:
            a2 = actions.fallback(legal2)
        self.last_action_indices = np.array([a1, a2], dtype=np.int64)
        return self.last_action_indices

    def _maybe_random(self, a, legal):
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(legal)))
        return a

    def as_policy(self, env):
        """policy(obs, mask) -> actions for the shared env (reads env's live battle)."""
        def policy(obs, mask):
            return self.choose(env.get_wrapper_attr("battle"), mask)
        return policy

    def update_state(self, battle, state):
        pass

    def slot_action(self, battle, slot, legal, state, taken):
        raise NotImplementedError

    def _waiting_slot(self, battle, slot, legal):
        """Slots that cannot act this request (forced switch of the other slot): pass."""
        if any(battle.force_switch) and not battle.force_switch[slot]:
            return 0 if legal[0] else int(np.flatnonzero(legal)[0])
        return None


class AttackPilot(Pilot):
    """6.2: attack rule only; forced switches send the first non-fainted bench Pokemon in file order."""

    name = "attack"

    def slot_action(self, battle, slot, legal, state, taken):
        a = self._waiting_slot(battle, slot, legal)
        if a is not None:
            return a
        if battle.force_switch[slot] or battle.active_pokemon[slot] is None:
            return forced_switch_choice(battle, legal)
        return attack_choice(battle, slot, legal)


class PerishPilot(Pilot):
    """6.3: SETUP -> STALL -> ESCAPE -> CLEANUP, with the fallback to the attack rule."""

    name = "perish"

    def update_state(self, battle, state):
        ours = {to_id_str(m.species): m for m in battle.team.values()}
        if any(mechanics.perish_count(m) is not None for m in battle.opponent_active_pokemon) or any(
                mechanics.PERISH_EFFECTS.keys() & m.effects.keys() for m in battle.opponent_team.values()):
            state["song_landed"] = True
        if not state.get("song_landed") and (ours[config.GOTHITELLE].fainted or ours[config.GENGAR].fainted):
            state["fallback"] = True  # 6.3 item 5: lost a key piece before the song landed

    def phase(self, battle, state):
        if state.get("fallback"):
            return "FALLBACK"
        actives = {to_id_str(m.species): m for m in battle.active_pokemon if m is not None and not m.fainted}
        our_counts = {s: mechanics.perish_count(m) for s, m in actives.items()}
        opp_counts = [mechanics.perish_count(m) for m in battle.opponent_active_pokemon
                      if m is not None and not m.fainted]
        if any(k is not None and k <= 1 for k in our_counts.values()):
            return "ESCAPE"
        if (config.GOTHITELLE in actives and config.GENGAR in actives
                and all(k is None for k in our_counts.values()) and all(k is None for k in opp_counts)
                and self._song_pp(actives[config.GENGAR]) > 0):
            return "SETUP"
        if any(k in (3, 2) for k in opp_counts):
            return "STALL"
        return "CLEANUP"

    @staticmethod
    def _song_pp(gengar):
        move = gengar.moves.get("perishsong")
        return 0 if move is None else move.current_pp

    def slot_action(self, battle, slot, legal, state, taken):
        a = self._waiting_slot(battle, slot, legal)
        if a is not None:
            return a
        mon = battle.active_pokemon[slot]
        if battle.force_switch[slot] or mon is None:
            if state.get("fallback"):
                return forced_switch_choice(battle, legal)
            ours = {to_id_str(m.species): m for m in battle.team.values()}
            core_clear = all(mechanics.perish_count(ours[s]) is None and not ours[s].fainted
                             for s in (config.GOTHITELLE, config.GENGAR))
            prefer = (config.GOTHITELLE, config.GENGAR) if core_clear else ()
            return forced_switch_choice(battle, legal, prefer)
        phase = self.phase(battle, state)
        state["last_phase"] = phase
        species = to_id_str(mon.species)
        if phase == "FALLBACK" or phase == "CLEANUP":
            return attack_choice(battle, slot, legal)
        if phase == "ESCAPE":
            k = mechanics.perish_count(mon)
            if k is not None and k <= 1:
                team = list(battle.team.values())
                for target in BENCH_ESCAPE_ORDER:
                    for a in actions.SWITCH_RANGE:
                        if legal[a] and to_id_str(team[a - 1].species) == target and a not in taken \
                                and mechanics.perish_count(team[a - 1]) is None:
                            return a
                return attack_choice(battle, slot, legal)
            return self._stall(battle, slot, mon, legal)
        if phase == "SETUP":
            if species == config.GENGAR:
                for a in np.flatnonzero(legal[7:27]) + 7:
                    move = _move_at(mon, a)
                    if move is not None and move.id == "perishsong":
                        return int(a)
                return attack_choice(battle, slot, legal)
            return self._stall(battle, slot, mon, legal)
        return self._stall(battle, slot, mon, legal)  # STALL

    @staticmethod
    def _stall(battle, slot, mon, legal):
        """Protect unless it protected last turn, else the attack rule. Never switches."""
        if mon.protect_counter == 0:
            a = _protect_action(mon, legal)
            if a is not None:
                return a
        return attack_choice(battle, slot, legal)


PILOTS = {"attack": AttackPilot, "perish": PerishPilot}


class PilotPlayer(Player):
    """A pilot as a poke-env player (H1). Brings all 4 in file order."""

    def __init__(self, pilot, **kwargs):
        super().__init__(**kwargs)
        self.pilot = pilot

    def choose_move(self, battle):
        a = self.pilot.choose(battle)
        return DoublesEnv.action_to_order(a, battle, strict=True)

    def teampreview(self, battle):
        from vgc.teams import fixed_teampreview
        return fixed_teampreview(battle)

    def _battle_finished_callback(self, battle):
        self.pilot.forget(battle.battle_tag)
