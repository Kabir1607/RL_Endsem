"""Reward (context.md Section 7.2), imported by every arm through make_env(..., reward=...).

    r'_t = r_t + gamma * Phi(s_{t+1}) - Phi(s_t),   Phi(terminal) := 0,   Phi(s_0) = 0,   gamma = config.GAMMA

r = +1 win, -1 loss, 0 tie, on the final step only. Two potentials over all 4 Pokemon of each side's open
team sheet (an opponent not yet on the field counts as full HP, alive):

    baseline:  Phi = 0.5 (HP_ours - HP_opp) / N + 0.5 (alive_ours - alive_opp) / N
    perish:    Phi = 0.5 (HP_ours - HP_opp) / N + 0.5 (life_ours - life_opp) / N
               life = sum over non-fainted p of l(p),  l(p) = k / 4 if p has perish count k in {3, 2, 1}
               and p is trapped (mechanics.is_trapped), else 1.

Both are potential-based (Ng et al. 1999), so neither changes the optimal policy; no arm is ever paid
for using Perish Song itself. poke-env's reward_computing_helper is not used (it has no gamma).
"""

from vgc import config, mechanics, teamsheet

KINDS = ("baseline", "perish")


def _life(mon, battle, opponent, kind):
    if mon is None:  # opponent not yet on the field: alive, no counter
        return 1.0
    if mon.fainted:
        return 0.0
    if kind == "baseline":
        return 1.0
    k = mechanics.perish_count(mon)
    if k is not None and mechanics.is_trapped(mon, battle, opponent=opponent):
        return k / 4.0
    return 1.0


def _hp(mon):
    return 1.0 if mon is None else mon.current_hp_fraction


def side_terms(battle, team_id, kind):
    """((HP_ours, life_ours), (HP_opp, life_opp)) with life = alive count for the baseline potential."""
    ours = teamsheet.our_mons(battle)
    theirs = teamsheet.opp_mons(battle, team_id)
    ours_t = (sum(_hp(m) for m in ours), sum(_life(m, battle, False, kind) for m in ours))
    theirs_t = (sum(_hp(m) for m in theirs), sum(_life(m, battle, True, kind) for m in theirs))
    return ours_t, theirs_t


def potential(battle, team_id, kind):
    """Phi(s) in [-1, 1] for a non-terminal state."""
    if kind not in KINDS:
        raise ValueError(f"unknown reward {kind!r}; known: {KINDS}")
    (hp_o, life_o), (hp_t, life_t) = side_terms(battle, team_id, kind)
    return 0.5 * (hp_o - hp_t) / config.N_TEAM + 0.5 * (life_o - life_t) / config.N_TEAM


def terminal_reward(battle):
    return 1.0 if battle.won else (-1.0 if battle.lost else 0.0)


class ShapedReward:
    """Per-battle shaping state for one side. reset() at s_0, step() once per agent step."""

    def __init__(self, kind, gamma=config.GAMMA):
        if kind not in KINDS:
            raise ValueError(f"unknown reward {kind!r}; known: {KINDS}")
        self.kind = kind
        self.gamma = gamma

    def reset(self, battle, team_id):
        self.team_id = team_id
        phi0 = potential(battle, team_id, self.kind)
        if abs(phi0) > 1e-9:  # a re-attached half-played battle would show up here (NOTES.md)
            raise RuntimeError(f"{battle.battle_tag}: Phi(s_0) = {phi0}, expected 0")
        self.phi_prev = 0.0
        self.k = 0
        self.disc_shaping = 0.0
        self.shaped_return = 0.0
        self.max_abs_shaping = 0.0

    def step(self, battle):
        """Shaped reward for the transition into the current state of `battle`."""
        if battle.finished:
            r, phi = terminal_reward(battle), 0.0  # Phi(terminal) = 0
        else:
            r, phi = 0.0, potential(battle, self.team_id, self.kind)
        shaping = self.gamma * phi - self.phi_prev
        self.disc_shaping += self.gamma ** self.k * shaping
        self.max_abs_shaping = max(self.max_abs_shaping, abs(shaping))
        self.k += 1
        self.phi_prev = phi
        reward = r + shaping
        self.shaped_return += reward
        return reward, r
