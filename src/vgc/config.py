"""All constants of the Perish study (context.md Sections 2 and 10). Imported by every arm.

Never edit this file in the middle of a batch of runs (context.md invariant 12). Sizes that depend on the
team files are derived from them; nothing here is tuned per arm.
"""

import os
import secrets
from pathlib import Path

from poke_env.ps_client import ServerConfiguration

ROOT = Path(__file__).resolve().parents[2]
TEAMS_DIR = ROOT / "perish_study_teams" / "Teams"
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"  # downloaded opponent checkpoints (git-ignored)
VGCBENCH_DIR = ROOT / "third_party" / "vgc-bench"  # submodule pinned at bb493b6 (NOTES.md)

# ---------- battle setup ----------

# Custom format (showdown-custom-formats.ts): [Gen 9] VGC 2025 Reg I + Terastal Clause. Tera is banned by the
# server for both sides (invariant 4); open team sheets, bring 4, level 50 come from Reg I.
BATTLE_FORMAT = "gen9vgc2025reginotera"
# Local server started with scripts/start_showdown.sh; SHOWDOWN_PORT selects another one (default 8000).
SHOWDOWN_PORT = int(os.environ.get("SHOWDOWN_PORT", 8000))
SERVER_CONFIGURATION = ServerConfiguration(
    f"ws://localhost:{SHOWDOWN_PORT}/showdown/websocket", "https://play.pokemonshowdown.com/action.php?")
N_TEAM = 4
N_SLOTS = 2  # active slots per side (doubles)

OUR_TEAM_FILE = TEAMS_DIR / "ours" / "ours_perish_trap.txt"
ENVS = ("A", "B")
# Team ids are the file-name prefixes, e.g. "A01" for env_a/A01_trick_room_sun.txt.
ENV_TEAM_FILES = {
    env: {p.name.split("_")[0]: p for p in sorted((TEAMS_DIR / f"env_{env.lower()}").glob("*.txt"))}
    for env in ENVS
}
TRAIN_TEAMS = {env: tuple(f"{env}{i:02d}" for i in range(1, 8)) for env in ENVS}  # 01-07 (invariant 8)
EVAL_TEAMS = {env: tuple(f"{env}{i:02d}" for i in range(8, 11)) for env in ENVS}  # 08-10, held out
TEAM_PATHS = {tid: p for files in ENV_TEAM_FILES.values() for tid, p in files.items()}
for _env in ENVS:
    assert set(TRAIN_TEAMS[_env]) | set(EVAL_TEAMS[_env]) == set(ENV_TEAM_FILES[_env]), _env

# Our species in file order; slots 1-2 lead (invariant 3).
GOTHITELLE, GENGAR, INCINEROAR, AMOONGUSS = "gothitelle", "gengar", "incineroar", "amoonguss"

# ---------- action space (poke-env DoublesEnv, gen 9; NOTES.md) ----------

ACT_LEN = 107  # per slot: 0 pass, 1-6 switch, 7-26 move x target, then mega/z/dynamax/tera blocks of 20
PASS = 0
SWITCH_ACTIONS = range(1, 7)
MOVE_ACTIONS = range(7, 27)
GIMMICK_ACTIONS = range(27, ACT_LEN)  # never legal: no mega/z/dynamax in gen 9, Tera banned by the format
TERA_ACTIONS = range(87, ACT_LEN)

# ---------- MDP ----------

GAMMA = 0.99  # MUST be every learner's gamma; reward.py imports it from here
MAX_EPISODE_STEPS = 300  # safety truncation in decision steps (truncated=True)

# ---------- network (invariant 10): VGC-Bench's AttentionExtractor, as in its train.py ----------

NET_ARCH = dict(d_model=256, embed_len=32, num_heads=4, num_layers=3)
DEVICE = "cuda"  # falls back to cpu in code when unavailable
TORCH_THREADS = 1

# ---------- budget and seeds ----------

TOTAL_STEPS = 200_000  # decision steps per run, identical for every arm (invariant 6)
SEEDS = (0, 1, 2)
DDQN_SEEDS = (0, 1, 2)

# ---------- evaluation (context.md Section 9) ----------

EVAL_FREQ = 10_000
N_EVAL = 90  # 30 per held-out team
N_FINAL_EVAL = 300  # 100 per held-out team
WILSON_Z = 1.959964
DISCOVERY_THRESHOLD = 0.5  # perish_use_rate for discovery_step
DISCOVERY_CONSECUTIVE = 2

# ---------- H1 (context.md Section 7.1) ----------

H1_BATTLES_PER_TEAM = 100  # x 10 teams = 1,000 battles per (env, pilot)

# ---------- DDQN (context.md Section 8; defaults, not tuned) ----------

DDQN_N_STEP = 3
DDQN_BUFFER_CAPACITY = TOTAL_STEPS
DDQN_LEARNING_STARTS = 5_000
DDQN_TRAIN_FREQ = 1  # gradient steps per environment step
DDQN_BATCH_SIZE = 128
DDQN_LR = 1e-4
DDQN_GRAD_CLIP = 10.0
DDQN_TAU = 0.005
DDQN_EPS_START = 1.0
DDQN_EPS_END = 0.05
DDQN_EPS_FRACTION = 0.25  # of TOTAL_STEPS
PER_ALPHA = 0.6
PER_BETA_START = 0.4
PER_BETA_END = 1.0
PER_EPS = 1e-6

# ---------- opponents ----------

OPPONENT = "heuristic"  # default opponent of make_env; see opponents.py for the others

# ---------- Showdown accounts ----------

MAX_USERNAME_LEN = 18  # longer names are cut by Showdown and poke-env then fails its login check
# Random per process launch: Showdown re-attaches an orphaned battle to the next login with the same name.
LAUNCH_TAG = secrets.token_hex(2)
ROLE_ABBREV = {"agent": "ag", "opp": "op", "eval": "ev", "evopp": "eo"}


def account_name(prefix, role, tag=None):
    """Unique per process, run and role, e.g. ddqnA0_ev_3f9a. prefix: at most 10 characters."""
    name = f"{prefix}_{ROLE_ABBREV[role]}_{tag or LAUNCH_TAG}"
    assert len(name) <= MAX_USERNAME_LEN, name
    return name


def run_id(arm, env, reward, seed):
    return f"{arm}_{env}_{reward}_s{seed}"
