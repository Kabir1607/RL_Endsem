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
| `opponent` | default `config.OPPONENT` = the pool `("bc", "bcsp20", "bcsp100")`. Also any single agent (`heuristic`, `random`, `maxbp`, `bc`, `bcsp1`, `bcsp5`, `bcsp20`, `bcsp50`, `bcsp100`; see `vgc/opponents.py`), a tuple of agents (equal weights) or a dict `{agent: weight}` |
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

### Opponent pool

Training draws one opponent agent per battle (seeded, independent of the team draw, so a seed's team
sequence is the same for every pool). The battle summary says which: `info["battle_end"]["opponent"]`.
Evaluation plays `config.EVAL_OPPONENTS` = the training agents plus a **held-out agent**, `bcsp70`
(never trained against; same family, same strength as `bcsp100`: 0.707 vs the heuristic). It is stratified
over held-out team × agent: `N_EVAL = 120` = 3 teams × 4 agents × 10 battles (spec: 90), `N_FINAL_EVAL =
300` = 25 per cell. `win_rate_train_agents` and `win_rate_heldout_agents` split the result. Every arm must
use the same pools.

## 4. Several processes

Usernames are `<arm><env><seed>_<role>_<4 random hex>`: the hex part is new per process launch, so runs
never share accounts. Run one env per process for training and parallelise with processes; a training
env and an evaluation env (`role="eval"`) in the same process is fine.

## 5. The network (every arm, invariant 10)

`vgc/net.py`: VGC-Bench's Transformer extractor (d_model 256, 3 layers, 4 heads), with its input
projection sized for our 591-float chunks.

* **PPO arms:** plain `stable_baselines3.PPO` with `net.PerishPolicy` (VGC-Bench's masked actor-critic:
  masked logits, slot 2 masked given slot 1, separate actor/critic extractors). Not `MaskablePPO`: the
  masking is inside the policy. Unlike VGC-Bench's original, `model.predict(...)` is masked too.
* **DDQN:** `net.make_extractor()` is the torso (output `(batch, 256)`); put the heads on it.
* **Greedy policy for evaluation:** `net.policy_fn(model)` → `policy_fn(obs, mask) -> int64 (2,)`.

```python
from stable_baselines3 import PPO
from vgc import config, net
model = PPO(net.PerishPolicy, env, gamma=config.GAMMA, policy_kwargs=net.ppo_policy_kwargs(), seed=seed)
```

Pass every other hyperparameter explicitly (SB3 defaults are not ours), and γ from `config.GAMMA`.

## 6. Evaluation

```python
from vgc.evaluate import evaluate, make_eval_env
eval_env = make_eval_env("A", seed=0, arm="ppo")       # held-out teams 08-10 x EVAL_OPPONENTS; build once
summary = evaluate(policy_fn, env=eval_env, n=120)     # 10 per team x agent cell, fixed order, greedy
```

`summary` has: `eval_n, wins, losses, ties, win_rate, wilson_low, wilson_high, wr_08, wr_09, wr_10,
perish_use_rate, perish_win_share, seq_completion_rate, mean_len_steps, mean_len_turns, fallback_rate,
truncated, win_rate_train_agents, win_rate_heldout_agents`, plus `cells`: one record per held-out team × opponent agent (`opp_team, opponent, battles,
wins, losses, win_rate, perish_use_rate, perish_win_share, seq_completion_rate`). `n` must be a multiple
of 3 × (number of evaluation agents) = 12. A scripted pilot evaluates the same way: `evaluate(PerishPilot().as_policy(eval_env),
env=eval_env, n=90)`. Style metrics are in `vgc/style_metrics.py` (spec definitions; Aarush's logger
replaces them under the same names).

## 7. Recording a run (common run format)

```python
from vgc.recorder import RunRecorder, seed_everything
from vgc.callbacks import EvalCurveCallback, TrainEpisodeLogger

seed_everything(seed)
env = make_env("A", "train", seed, reward="baseline", arm="ppo")
rec = RunRecorder("ppo", "A", "baseline", seed)        # runs/ppo_A_baseline_s0/, builds its eval env
model = PPO(net.PerishPolicy, env, ...)
rec.write_run_config(hyperparameters, train_env=env)   # config, git commit, versions, accounts
model.learn(config.TOTAL_STEPS, callback=[TrainEpisodeLogger(rec), EvalCurveCallback(rec)])
rec.close()
```

`EvalCurveCallback` evaluates at step 0 and every `EVAL_FREQ` steps (writes `eval.csv` and the per team ×
agent rows of `eval_cells.csv`, saves
`ckpt/step_<n>.zip`, redraws `learning_curve.png`), stops at exactly `TOTAL_STEPS` and runs the final
evaluation (`final_eval.csv`, 300 battles). `TrainEpisodeLogger` writes `train_episodes.csv`.
Non-SB3 arms call the recorder directly: `rec.evaluate(step, policy_fn, save_checkpoint)`,
`rec.episode_end(step, info["battle_end"])`, `rec.final(step, policy_fn)`, `rec.log_scalars(step, {...})`.
The recorder refuses to overwrite an existing run (`overwrite=True` to replace) and warns if `src/` or
the team files have uncommitted changes. Smoke runs: `RunRecorder(..., suffix="smoke", n_eval=12)`.

Timing on the dev laptop: one 90-battle evaluation of the Transformer policy takes about 12 s (CPU), so a
120-battle evaluation about 16 s.
