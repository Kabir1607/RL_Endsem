"""Open team sheets: parse every team file into per-Pokemon sets and look battle Pokemon up by species.

Rows are keyed by species, never by list position (context.md Section 12). The opponent's sheet is the
team file our teambuilder sent; `identify_team` cross-checks it from team preview.
"""

from dataclasses import dataclass

from poke_env.battle import PokemonType
from poke_env.data import GenData
from poke_env.data.normalize import to_id_str
from poke_env.stats import compute_raw_stats
from poke_env.teambuilder import Teambuilder

from vgc import config

GEN_DATA = GenData.from_gen(9)
DEFAULT_LEVEL = 100
DEFAULT_IV = 31
DEFAULT_EV = 0
DEFAULT_NATURE = "serious"


@dataclass(frozen=True)
class MonSheet:
    """One Pokemon's full set. Every name is a Showdown id."""
    species: str
    item: str
    ability: str
    nature: str
    level: int
    evs: tuple
    ivs: tuple
    moves: tuple  # move ids in file order
    stats: tuple  # actual stats (hp, atk, def, spa, spd, spe)
    types: tuple  # PokemonType, 1 or 2 entries


def parse_mon(tb_mon):
    species = to_id_str(tb_mon.species or tb_mon.nickname)
    if species not in GEN_DATA.pokedex:
        raise ValueError(f"unknown species {species!r}")
    level = tb_mon.level or DEFAULT_LEVEL
    evs = tuple(tb_mon.evs or [DEFAULT_EV] * 6)
    ivs = tuple(tb_mon.ivs or [DEFAULT_IV] * 6)
    nature = to_id_str(tb_mon.nature or DEFAULT_NATURE)
    return MonSheet(
        species=species,
        item=to_id_str(tb_mon.item or ""),
        ability=to_id_str(tb_mon.ability or ""),
        nature=nature,
        level=level,
        evs=evs,
        ivs=ivs,
        moves=tuple(to_id_str(m) for m in tb_mon.moves),
        stats=tuple(compute_raw_stats(species, list(evs), list(ivs), level, nature, GEN_DATA)),
        types=tuple(PokemonType.from_name(t) for t in GEN_DATA.pokedex[species]["types"]),
    )


def read_team(path):
    return path.read_text().strip()


def parse_team_file(path):
    """[MonSheet, ...] in file order."""
    return [parse_mon(m) for m in Teambuilder.parse_showdown_team(read_team(path))]


def packed(path):
    return Teambuilder.join_team(Teambuilder.parse_showdown_team(read_team(path)))


OUR_SHEETS = parse_team_file(config.OUR_TEAM_FILE)
OUR_SPECIES = tuple(m.species for m in OUR_SHEETS)
OPP_SHEETS = {tid: parse_team_file(p) for tid, p in config.TEAM_PATHS.items()}
OPP_PACKED = {tid: packed(p) for tid, p in config.TEAM_PATHS.items()}
OPP_SPECIES = {tid: frozenset(m.species for m in sheets) for tid, sheets in OPP_SHEETS.items()}

assert OUR_SPECIES == (config.GOTHITELLE, config.GENGAR, config.INCINEROAR, config.AMOONGUSS), OUR_SPECIES
assert all(len(s) == config.N_TEAM for s in OPP_SHEETS.values())
assert len(set(OPP_SPECIES.values())) == len(OPP_SPECIES), "two team files share a species set"


def env_of(team_id):
    return team_id[0]


def identify_team(battle):
    """Team id whose species set equals the opponent's team preview. Raises unless exactly one matches."""
    species = frozenset(to_id_str(m.species) for m in battle.teampreview_opponent_team)
    matches = [tid for tid, s in OPP_SPECIES.items() if s == species]
    if len(matches) != 1:
        raise ValueError(f"cannot identify opponent team from {sorted(species)}: {matches}")
    return matches[0]


def our_mons(battle):
    """Our 4 battle Pokemon in team-file order."""
    by_species = {to_id_str(m.species): m for m in battle.team.values()}
    return [by_species[s] for s in OUR_SPECIES]


def opp_mons(battle, team_id):
    """The opponent's 4 Pokemon in their sheet order; None while not revealed on the field.

    Team-preview and team-sheet Pokemon objects have max_hp 0 until they appear, so they count as
    unrevealed (full HP, alive) rather than fainted.
    """
    revealed = {to_id_str(m.species): m for m in battle.opponent_team.values() if m.max_hp}
    return [revealed.get(s.species) for s in OPP_SHEETS[team_id]]
