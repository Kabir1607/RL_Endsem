"""context.md test 6, from battle logs: the Perish pilot sings in >= 90% of battles where Gothitelle and
Gengar survive turn 1 and escapes at count 1 (none of our Pokemon faint from the count); the attack pilot
never uses Perish Song or Protect. Needs a Showdown server (see conftest)."""

import asyncio

from poke_env import AccountConfiguration

from vgc import config, mechanics, teamsheet
from vgc.opponents import make_opponent
from vgc.pilots import PILOTS, PilotPlayer
from vgc.teams import StratifiedOpponentTeambuilder, fixed_teampreview

N_PER_TEAM = 2  # x 10 Env A teams = 20 battles


def play(pilot_name, opponent="bc"):
    tag = f"tp{pilot_name[0]}"
    us = PilotPlayer(PILOTS[pilot_name](), account_configuration=AccountConfiguration(config.account_name(tag, "agent"), None),
                     battle_format=config.BATTLE_FORMAT, server_configuration=config.SERVER_CONFIGURATION,
                     team=teamsheet.read_team(config.OUR_TEAM_FILE), accept_open_team_sheet=True,
                     max_concurrent_battles=4, log_level=40)
    opp = make_opponent(opponent, account_configuration=AccountConfiguration(config.account_name(tag, "opp"), None),
                        server_configuration=config.SERVER_CONFIGURATION,
                        team=StratifiedOpponentTeambuilder(config.ENV_TEAM_FILES["A"], N_PER_TEAM, pool=opponent),
                        accept_open_team_sheet=True, max_concurrent_battles=4, log_level=40)
    opp.teampreview = fixed_teampreview
    asyncio.run(us.battle_against(opp, n_battles=N_PER_TEAM * 10))
    return list(us.battles.values())


def our_moves(battle):
    us = battle.player_role
    return [m[3] for m in battle._replay_data if len(m) > 3 and m[1] == "move" and m[2].startswith(us)]


def core_survived_turn1(battle):
    """Neither Gothitelle nor Gengar fainted before the turn-2 marker."""
    us = battle.player_role
    for m in battle._replay_data:
        if len(m) > 2 and m[1] == "turn" and m[2] == "2":
            return True
        if len(m) > 2 and m[1] == "faint" and m[2].startswith(us) and m[2].split(": ")[1] in ("Gothitelle", "Gengar"):
            return False
    return True  # battle ended in turn 1 without either fainting


def unavoidable_check(battle):
    """Per turn with own perish faints: (turn, own perish faints, own actives at count 1 at turn start,
    living bench Pokemon at turn start), replayed from the log."""
    us = battle.player_role
    team = {"Gothitelle", "Gengar", "Incineroar", "Amoonguss"}
    fainted, slot, count = set(), {}, {}
    out, turn, at_start, pending0, faints_this_turn = [], 0, None, set(), 0

    def close_turn():
        if at_start is not None and faints_this_turn:
            out.append((turn, faints_this_turn, *at_start))

    for m in battle._replay_data:
        if len(m) < 3:
            continue
        kind = m[1]
        if kind == "turn":
            close_turn()
            turn, faints_this_turn = int(m[2]), 0
            active = set(slot.values())
            counted1 = sum(1 for name in active if count.get(name) == 1)
            at_start = (counted1, len(team - fainted - active))
        elif kind in ("switch", "drag") and m[2].startswith(us):
            pos, name = m[2].split(": ", 1)
            old = slot.get(pos)
            count.pop(old, None)
            slot[pos] = name
        elif kind == "-start" and m[2].startswith(us) and m[3].startswith("perish"):
            name = m[2].split(": ", 1)[1]
            count[name] = int(m[3][len("perish"):])
            if count[name] == 0:
                pending0.add(name)
        elif kind == "faint" and m[2].startswith(us):
            pos, name = m[2].split(": ", 1)
            fainted.add(name)
            slot.pop(pos, None)
            if name in pending0:
                pending0.discard(name)
                faints_this_turn += 1
    close_turn()
    return out


def test_perish_pilot(showdown):
    battles = play("perish")
    eligible = [b for b in battles if core_survived_turn1(b)]
    sang = [b for b in eligible if "Perish Song" in our_moves(b)]
    assert len(sang) >= 0.9 * len(eligible), (len(sang), len(eligible))
    logs = [mechanics.parse_perish_log(b) for b in battles]
    songs = [s for log in logs for s in log.songs]
    assert songs
    # ESCAPE works: our Pokemon only faint from the count when no bench Pokemon was left to switch to
    for b in battles:
        for turn, perish_faints, counted1, bench in unavoidable_check(b):
            assert perish_faints <= max(0, counted1 - bench), (b.battle_tag, turn, perish_faints, counted1, bench)
    assert sum(len(s.escaped) for s in songs) > 0


def test_attack_pilot(showdown):
    for battle in play("attack"):
        moves = our_moves(battle)
        assert "Perish Song" not in moves and "Protect" not in moves, moves
