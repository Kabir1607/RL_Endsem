# Using the shared environment

Everything here is shared by all four arms; import it, never copy it (context.md invariant 11).

## 1. Setup (once per laptop)

Needs git, [uv](https://docs.astral.sh/uv/) and Node ≥ 22 with npm. From the repo root:

```bash
git submodule update --init --depth 1 third_party/vgc-bench pokemon-showdown   # not --recursive
bash scripts/setup.sh
```

`setup.sh` makes `venv/` (Python 3.13, `requirements.txt`, this repo in editable mode), builds the pinned
Showdown fork with our custom format `gen9vgc2025reginotera` (Reg I + Terastal Clause), validates the
team files and downloads the VGC-Bench opponent checkpoints into `models/`. Re-running it is safe.

Pinned versions: VGC-Bench `bb493b6` (last commit with Reg G/I), its poke-env fork `379a046`, its
Showdown fork `b6225a1`, stable-baselines3 / sb3-contrib 2.8.0, torch 2.12.0. Do not upgrade them on one
laptop only.

## 2. Start the server and check everything

```bash
bash scripts/start_showdown.sh            # port 8000; keep it running in its own terminal
venv/bin/python -m pytest -rs             # 18 tests; the live ones say "skipped" if no server is up
```

A different port: `SHOWDOWN_PORT=8001 bash scripts/start_showdown.sh` and the same variable for Python
(`SHOWDOWN_PORT=8001 venv/bin/python ...`). Restart the server before each batch of runs.

## 3. Create an env, read observations and masks, step

```python
import numpy as np
from vgc.env import make_env
from vgc import actions

env = make_env("A", "train", seed=0, reward="baseline", arm="ppo")   # gymnasium.Env (SB3 Monitor)
obs, info = env.reset()
obs["observation"]       # float32 (7092,): VGC-Bench's 12 x 578 chunks + our 13 additions per chunk
obs["action_mask"]       # int8 (214,): slot 1's 107 entries, then slot 2's
mask = env.get_wrapper_attr("action_masks")()   # same, bool (what sb3-contrib reads)

rng = np.random.default_rng(0)
done = False
while not done:
    a = actions.random_legal(obs["action_mask"], rng)              # int64 (2,), one action per slot
    obs, reward, terminated, truncated, info = env.step(a)
    done = terminated or truncated
print(info["battle_end"])   # opp_team, outcome, len_steps/turns, disc_shaping_sum, perish stats, ...
```

`make_env(env_name, split, seed, role="train", reward="baseline", opponent="heuristic", arm="env", ...)`

| Argument | Values |
|---|---|
| `env_name` | `"A"` (Perish favoured), `"B"` (Perish countered) |
| `split` | `"train"`: uniform random team per battle from teams 01–07 (seeded); `"eval"`: held-out 08–10, `n_per_team` each, fixed order; `"all"`: all 10, stratified |
| `role` | `"train"` or `"eval"` (selects the Showdown accounts, so a train and an eval env can live in one process) |
| `reward` | `"baseline"` or `"perish"` (potential-based shaping, γ = `config.GAMMA`) |
| `opponent` | `heuristic`, `random`, `maxbp`, `bc`, `bcsp1`, `bcsp5`, `bcsp20`, `bcsp50`, `bcsp100` (see `vgc/opponents.py`) |
| `arm` | ≤ 6 characters, used in usernames, e.g. `ppo`, `ppopa`, `bc`, `ddqn` |

Action layout per slot (`vgc/actions.py`): 0 pass, 1–6 switch to `battle.team[i-1]` (file order),
7–26 move `m` (0–3, file order) at target `t` (−2..2): `7 + 5m + t + 2`. Targets 1, 2 are the opposing
slots, −1, −2 ours, 0 none/spread. 27–106 (gimmicks, Tera) are never legal: the format bans Tera.

Joint legality: per-slot masks cannot forbid both slots switching to the same Pokémon or a voluntary
double pass. The env fixes such pairs with one deterministic rule (`actions.resolve_joint`) and counts
it (`info["fallback"]`, `battle_end["fallback_count"]`). To avoid it, pick slot 2 from
`actions.slot2_mask(actions.split(mask), a1)`; VGC-Bench's policy does exactly that.

The live battle (for pilots and logging) is `env.get_wrapper_attr("battle")`. One step is one decision
request for both slots; requests where only the opponent acts are skipped inside the env.

## 4. Several processes

Usernames are `<arm><env><seed>_<role>_<4 random hex>`: the hex part is new per process launch, so runs
never share accounts. Run one env per process for training and parallelise with processes; a training
env and an evaluation env (`role="eval"`) in the same process is fine.

## 5. Not yet in this file

Evaluation (`evaluate(policy_fn, env_name, n)`), the run recorder and style metrics are still being
written; this section will describe them.
