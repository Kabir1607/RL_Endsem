"""Opponent teambuilders: one (team, opponent agent) pair per battle.

Training: team uniformly random over an environment's training teams (invariant 7), opponent agent drawn
from the opponent pool with its weights; the two draws use separate seeded RNGs, so the team sequence of
a seed is the same whatever the pool. Evaluation and H1: stratified over team x opponent cells in a fixed
order. Each builder records what it sent (`sent`: team ids, `sent_opp`: agent names), so the env knows
the opponent's sheet and agent without guessing. yield_team() is called once per battle, at the start.
"""

import random

from poke_env.teambuilder import Teambuilder

from vgc import config
from vgc.teamsheet import OPP_PACKED


def fixed_teampreview(battle):
    """Bring all 4 in file order, so slots 1-2 lead (invariant 3). Used for both sides, every player."""
    for mon in battle.team.values():
        mon._selected_in_teampreview = True
    return "/team " + "".join(str(i) for i in range(1, config.N_TEAM + 1))


def parse_pool(spec):
    """Opponent spec -> ((name, weight), ...) with weights summing to 1.

    spec: a name ("bc"), a list/tuple of names (equal weights) or a dict {name: weight}.
    """
    if isinstance(spec, str):
        items = [(spec, 1.0)]
    elif isinstance(spec, dict):
        items = [(k, float(v)) for k, v in spec.items()]
    else:
        items = [(name, 1.0) for name in spec]
    names = [n for n, _ in items]
    if not items or len(set(names)) != len(names) or any(w <= 0 for _, w in items):
        raise ValueError(f"bad opponent pool {spec!r}")
    total = sum(w for _, w in items)
    return tuple((n, w / total) for n, w in items)


def pool_label(spec):
    """Short label for file names and run configs, e.g. "bc+bcsp20+bcsp100"."""
    return "+".join(n for n, _ in parse_pool(spec))


class OpponentTeambuilder(Teambuilder):
    def __init__(self, pool):
        self.pool = parse_pool(pool)
        self.opponents = tuple(n for n, _ in self.pool)
        self.sent = []
        self.sent_opp = []

    def next_cell(self):
        raise NotImplementedError

    def yield_team(self):
        tid, opp = self.next_cell()
        self.sent.append(tid)
        self.sent_opp.append(opp)
        return OPP_PACKED[tid]


class RandomOpponentTeambuilder(OpponentTeambuilder):
    """Team uniform over `team_ids` (default: the environment's training teams); opponent agent by weight."""

    def __init__(self, env, seed, team_ids=None, pool=config.OPPONENT):
        super().__init__(pool)
        self.team_ids = tuple(team_ids or config.TRAIN_TEAMS[env])
        self.rng = random.Random(seed)
        self.opp_rng = random.Random(f"opponent-{seed}")
        self.weights = tuple(w for _, w in self.pool)

    def next_cell(self):
        tid = self.rng.choice(self.team_ids)
        opp = self.opponents[0] if len(self.opponents) == 1 else \
            self.opp_rng.choices(self.opponents, weights=self.weights)[0]
        return tid, opp


class StratifiedOpponentTeambuilder(OpponentTeambuilder):
    """n_per_team battles against each team in a fixed order, cycling through the opponent agents within
    each team's block (so each team x agent cell gets n_per_team / k battles). restart() before each use."""

    def __init__(self, team_ids, n_per_team, pool=config.OPPONENT):
        super().__init__(pool)
        self.team_ids = tuple(team_ids)
        self.restart(n_per_team)

    def restart(self, n_per_team=None):
        if n_per_team is not None:
            k = len(self.opponents)
            if n_per_team % k:
                raise ValueError(f"n_per_team {n_per_team} is not divisible by {k} opponent agents")
            self.n_per_team = n_per_team
            self.schedule = [(tid, self.opponents[j % k]) for tid in self.team_ids for j in range(n_per_team)]
        self.i = 0

    def next_cell(self):
        cell = self.schedule[self.i % len(self.schedule)]
        self.i += 1
        return cell
