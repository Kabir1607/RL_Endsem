"""Opponent teambuilders: one team per battle, uniformly random over an environment's training teams
(invariant 7), or stratified over a fixed list (evaluation, H1). Each records the team ids it sent, so
the env knows the opponent's sheet without guessing."""

import random

from poke_env.teambuilder import Teambuilder

from vgc import config
from vgc.teamsheet import OPP_PACKED


def fixed_teampreview(battle):
    """Bring all 4 in file order, so slots 1-2 lead (invariant 3). Used for both sides, every player."""
    for mon in battle.team.values():
        mon._selected_in_teampreview = True
    return "/team " + "".join(str(i) for i in range(1, config.N_TEAM + 1))


class OpponentTeambuilder(Teambuilder):
    def __init__(self):
        self.sent = []

    def next_id(self):
        raise NotImplementedError

    def yield_team(self):
        tid = self.next_id()
        self.sent.append(tid)
        return OPP_PACKED[tid]


class RandomOpponentTeambuilder(OpponentTeambuilder):
    """Uniform over `team_ids` (default: the environment's training teams), from a seeded RNG."""

    def __init__(self, env, seed, team_ids=None):
        super().__init__()
        self.team_ids = tuple(team_ids or config.TRAIN_TEAMS[env])
        self.rng = random.Random(seed)

    def next_id(self):
        return self.rng.choice(self.team_ids)


class StratifiedOpponentTeambuilder(OpponentTeambuilder):
    """n_per_team battles against each team in a fixed order, then repeats. restart() before each use."""

    def __init__(self, team_ids, n_per_team):
        super().__init__()
        self.team_ids = tuple(team_ids)
        self.restart(n_per_team)

    def restart(self, n_per_team=None):
        if n_per_team is not None:
            self.n_per_team = n_per_team
            self.schedule = [tid for tid in self.team_ids for _ in range(n_per_team)]
        self.i = 0

    def next_id(self):
        tid = self.schedule[self.i % len(self.schedule)]
        self.i += 1
        return tid
