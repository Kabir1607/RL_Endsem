"""Probe one live battle and print what poke-env exposes (answers the VERIFY items of context.md 4.2).

Our side: Gengar uses Perish Song on turn 1, Gothitelle protects; afterwards each slot plays a random
legal non-gimmick action, except that a perish-counted active at count 1 switches out if it can.
Opponent: SimpleHeuristicsPlayer on one team file.

    venv/bin/python scripts/probe_battle.py --team A01 --battles 1
"""

import argparse
import random

import numpy as np
from poke_env import AccountConfiguration
from poke_env.battle import Effect
from poke_env.environment import DoublesEnv, SingleAgentWrapper
from poke_env.player import SimpleHeuristicsPlayer

from vgc import config, vgcbench
from vgc.teamsheet import OPP_PACKED, read_team

PERISH = {Effect.PERISH3: 3, Effect.PERISH2: 2, Effect.PERISH1: 1, Effect.PERISH0: 0}


class ProbeEnv(DoublesEnv):
    def __init__(self, **kw):
        super().__init__(**kw)
        from gymnasium.spaces import Box
        self.observation_spaces = {a: Box(-1, 1e4, shape=(vgcbench.OBS_LEN,), dtype=np.float32)
                                   for a in self.possible_agents}

    def embed_battle(self, battle):
        return vgcbench.embed_battle(battle, fake_rating=2000)

    def calc_reward(self, battle):
        return 0.0


def fixed_teampreview(battle):
    for mon in battle.team.values():
        mon._selected_in_teampreview = True
    return "/team 1234"


def describe(mon):
    if mon is None:
        return "None"
    eff = {e.name: v for e, v in mon.effects.items()}
    return (f"{mon.species}[hp={mon.current_hp_fraction:.2f} max={mon.max_hp} ab={mon.ability} "
            f"item={mon.item} pc={mon.protect_counter} eff={eff}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--team", default="A01")
    ap.add_argument("--battles", type=int, default=1)
    args = ap.parse_args()
    env = ProbeEnv(
        account_configuration1=AccountConfiguration(config.account_name("probe", "agent"), None),
        account_configuration2=AccountConfiguration(config.account_name("probe", "opp"), None),
        battle_format=config.BATTLE_FORMAT, server_configuration=config.SERVER_CONFIGURATION,
        team=read_team(config.OUR_TEAM_FILE), choose_on_teampreview=False, accept_open_team_sheet=True,
        log_level=40, strict=True)
    env.agent2.update_team(OPP_PACKED[args.team])
    env.agent1.teampreview = fixed_teampreview
    env.agent2.teampreview = fixed_teampreview
    opp = SimpleHeuristicsPlayer(battle_format=config.BATTLE_FORMAT, start_listening=False)
    wenv = SingleAgentWrapper(env, opp)
    rng = random.Random(0)
    for b in range(args.battles):
        obs, _ = wenv.reset()
        battle = env.battle1
        print(f"=== battle {battle.battle_tag} format={battle.format} teampreview={battle.teampreview}")
        print("our team order:", [m.species for m in battle.team.values()])
        print("teampreview_opponent_team:", [describe(m) for m in battle.teampreview_opponent_team])
        print("opponent_team at reset:", {k: describe(m) for k, m in battle.opponent_team.items()})
        print("opp sheet moves at reset:", {k: list(m.moves) for k, m in battle.opponent_team.items()})
        print("obs shape", obs["observation"].shape, "mask shape", obs["action_mask"].shape)
        done, step = False, 0
        while not done:
            battle = env.battle1
            mask = obs["action_mask"].reshape(2, config.ACT_LEN)
            print(f"\n-- step {step} turn {battle.turn} wait={battle._wait} to_move={env.agent1_to_move} "
                  f"force={battle.force_switch} trapped={battle.trapped} maybe_trapped={battle.maybe_trapped}")
            for i in range(2):
                print(f"  our{i}:", describe(battle.active_pokemon[i]), "legal:", list(np.flatnonzero(mask[i])))
                print(f"  opp{i}:", describe(battle.opponent_active_pokemon[i]))
            assert not mask[:, list(config.GIMMICK_ACTIONS)].any(), "gimmick legal"
            action = []
            for i in range(2):
                legal = [a for a in np.flatnonzero(mask[i])]
                mon = battle.active_pokemon[i]
                a = None
                if mon is not None and battle.turn == 1 and not any(battle.force_switch):
                    moves = list(mon.moves)[:4]
                    if mon.species == "gengar":
                        a = 7 + 5 * moves.index("perishsong") + 2
                    elif mon.species == "gothitelle":
                        a = 7 + 5 * moves.index("protect") + 2
                if a is None and mon is not None and Effect.PERISH1 in mon.effects:
                    sw = [x for x in legal if 1 <= x <= 6 and x not in action]
                    a = sw[0] if sw else None
                if a is None or a not in legal:
                    nonsw = [x for x in legal if x >= 7 and x < 27] or legal
                    choices = [x for x in nonsw if not (1 <= x <= 6 and x in action)] or nonsw
                    a = rng.choice(choices)
                action.append(a)
            print("  action:", action)
            obs, r, term, trunc, info = wenv.step(np.array(action, dtype=np.int64))
            done = term or trunc
            step += 1
        battle = env.battle1
        print(f"\n=== end: won={battle.won} lost={battle.lost} term={term} trunc={trunc} turns={battle.turn} steps={step}")
        print("final opponent_team:", {k: describe(m) for k, m in battle.opponent_team.items()})
        for ev in battle._replay_data:
            line = "|".join(ev)
            if any(k in line for k in ("perish", "faint", "Perish", "trap", "-activate", "|turn|", "|switch|",
                                       "|move|", "|win|", "|tie")):
                print("  log:", line)
    env.close()


if __name__ == "__main__":
    main()
