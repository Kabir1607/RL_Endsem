# Aarush's PPO implementation and run guide

## What the experiment tests

Both agents train from scratch with Stable-Baselines3 PPO. The baseline arm tests whether PPO
discovers Perish Trap from ordinary battle feedback. The perish-aware arm tests whether earlier
feedback about trapped Pokémon helps PPO learn to finish the sequence. Env A favors the strategy.
Env B contains opponents that can counter it. Compare battle wins with Perish Song use, sequence
completion, and Perish-related wins in each environment.

Tune on the baseline pilots first. Then freeze the configuration and run both rewards against the
same opponents with the same network, PPO settings, worker count, and seeds.

## Implementation map

| File | Responsibility |
|---|---|
| [`aarush_stuff/train_ppo.py`](aarush_stuff/train_ppo.py) | Resolves the CLI and config, starts training environments, builds the PPO learner, and runs checkpoint evaluations. Each worker receives the selected reward. |
| [`aarush_stuff/policy.py`](aarush_stuff/policy.py) | Makes the VGC-Bench Transformer dimensions configurable for the learner's actor and critic. It inherits the shared action-masking behavior. |
| [`aarush_stuff/ppo.toml`](aarush_stuff/ppo.toml) and [`ppo_settings.py`](aarush_stuff/ppo_settings.py) | Define and validate model dimensions, optimizer settings, rollout size, worker counts, CPU threads, devices, and run profiles. Variants apply in command-line order, followed by profile overrides. |
| [`aarush_stuff/ppo_benchmark.py`](aarush_stuff/ppo_benchmark.py) | Times rollout collection, environment steps, and PPO updates. Writes per-rollout timings and a post-warmup summary. |
| [`aarush_stuff/recording.py`](aarush_stuff/recording.py) | Adapts vector environment account metadata to the shared recorder. |
| [`aarush_stuff/analyze.py`](aarush_stuff/analyze.py) | Summarizes completed runs and plots individual seeds, win rate by elapsed time, and a Perish-win heatmap. |
| [`aarush_stuff/test_ppo_baseline.py`](aarush_stuff/test_ppo_baseline.py) | Checks config resolution, reward forwarding, benchmark accounting, worker metadata, and checkpoint reload for a custom architecture. |

The shared [environment](src/vgc/env.py) runs doubles battles against local Showdown. The
[encoder](src/vgc/encoder.py) adds Perish counters, trapping, Protect and slot information to the
VGC-Bench observation. One environment step is one joint decision for the learner's active slots.
The actor picks slot 1 and updates slot 2's legal-action mask before it picks slot 2. PPO samples
actions during training. The greedy policy plays evaluation battles.

The reference actor and critic each have a Transformer with width 256, three layers, four heads, and
32-wide embeddings. Reference PPO uses learning rate `3e-4`, 2,000 total decisions per update,
minibatches of 125, ten update epochs, and discount `0.99`. The learner defaults to CPU. One
worker runs in the learner process. Multiple workers run in spawned processes with distinct seeds
and Showdown accounts. Two workers divide a 2,000-decision rollout into 1,000 decisions each.
The pretrained opponent architectures come from their existing checkpoints.

## How the rewards work

The shared [reward code](src/vgc/reward.py) starts with a battle outcome of +1 for a win, −1 for a
loss, and 0 for a tie. It adds potential-based feedback at each decision:

```text
training reward = outcome reward + 0.99 × potential(next state) − potential(current state)
```

- **Baseline** estimates the advantage from the two sides' total HP and surviving Pokémon.
- **Perish-aware** keeps the HP term. It counts a trapped Pokémon at Perish count 3, 2, or 1 as
  0.75, 0.50, or 0.25 of a surviving Pokémon. A surviving Pokémon counts as 1 when the trap ends.
  The rule applies to both sides.

For example, if a full-HP opponent remains trapped as its count drops from 2 to 1, the perish-aware
potential improves even with the same HP on the board. Casting Perish Song alone carries no fixed
bonus. The potential is zero at the start and end of a completed battle, so the discounted shaping
terms cancel over the battle. Evaluation uses actual battle outcomes and the same style metrics
for both rewards.

## Setup

Finish the [shared dependency setup](docs/USAGE.md) first. This installs the pinned Python
dependencies, builds Showdown, and downloads the opponent checkpoints. The server is started
separately. With those files installed, the simulator, opponents, and training run locally.

Start the server in one terminal and keep it open:

```bash
cd /home/mushu/GitHub/RL_Endsem
export PATH="$HOME/.nvm/versions/node/v22.23.3/bin:$HOME/.local/bin:$PATH"
bash scripts/start_showdown.sh
```

In a second terminal:

```bash
cd /home/mushu/GitHub/RL_Endsem
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Under the [current upstream configuration](src/vgc/config.py), both rewards train against `bc`,
`bcsp20`, and `bcsp100` on teams 01–07. Evaluation uses teams 08–10 and adds `bcsp70` as a
held-out opponent. Each evaluation is balanced over the 12 team–opponent pairs.

## Run order

| Profile | Decision budget | Evaluation |
|---|---:|---|
| `smoke` | 64 | 12 battles at steps 0, 32, and 64, plus 12 final battles |
| `benchmark` | 10,000 | Five 2,000-decision rollouts, with the first rollout and update excluded from the throughput summary |
| `pilot` | 20,000 | 48 battles at steps 0, 10,000, and 20,000, plus 96 final battles |
| `main` | 200,000 | 120 battles at step 0 and every 10,000 steps, plus 300 final battles |

The benchmark profile skips held-out evaluations and checkpoints. It times the rollout and update
phases separately. Environment step time is part of rollout time. Linux memory samples sum the
Python learner and workers' resident memory. Shared pages can be counted more than once, and the
Showdown process is outside that total.

### 1. Smoke-test both rewards

```bash
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile smoke --reward baseline
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile smoke --reward perish
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile smoke --variant workers2 --variant narrow
```

### 2. Measure baseline throughput and learning

```bash
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile benchmark
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile benchmark --variant workers2
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile benchmark --variant workers4
```

Run the benchmarks sequentially. At the most promising worker count, try `--variant narrow`
(width 128), `--variant shallow` (two layers), or `--variant epochs5` if updates dominate runtime.
Then compare the reference and promising candidates with `--profile pilot` on matching seeds 0 and 1.
Compare held-out win rate against elapsed time and decision count before picking the main config.

```bash
venv/bin/python -m aarush_stuff.analyze --profile pilot
```

### 3. Train the paired comparison

Run all 12 combinations of two environments, two rewards, and seeds 0–2. Apply the same selected
`--config` and `--variant` flags in both commands. These examples use the reference configuration.

```bash
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile main --reward baseline
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile main --reward perish
venv/bin/python -m aarush_stuff.analyze --profile main
```

## Outputs and verification

Runs go to `aarush_stuff/runs/` by default. Each run records the resolved settings, reward,
opponent pools, worker accounts, device, trainable parameter count, revision, and local source
hashes in `run_config.json`. Add `--suffix repeat2` to keep a repeat in a separate directory.

- `train_episodes.csv`, `eval.csv`, `eval_cells.csv`, and `final_eval.csv` record training battles,
  evaluation results, and the breakdown by held-out team and opponent.
- `diagnostics.csv` estimates policy entropy and Perish Song probability when the move is legal,
  using samples on states visited by the greedy evaluation policy. These samples are for measurement.
  The actual evaluation actions remain greedy.
- `ckpt/` stores model checkpoints for runs with evaluation. Benchmark runs write
  `throughput.csv` and `throughput.json`.
- Analysis writes `run_summary.csv`, `learning_curves.png`, `win_rate_wall_time.png`, and
  `style_heatmap.png` under `aarush_stuff/figures/analysis/` by default. Report sequence completion
  and Perish-win share alongside win rate. Discovery is the first checkpoint in a run of two
  consecutive evaluations with Perish Song use of at least 50%, or `never`.

The latest test run passed 44 tests, including reward selection, worker configuration, and
checkpoint reload. Ten live tests skipped because no Showdown server was running. Earlier live
checks covered the baseline smoke profiles and short timing path against `bc` alone. The
perish-aware live smoke, full-pool benchmark, pilots, and main results are still pending.

The PPO implementation lives in `aarush_stuff/`. Its `.gitignore` excludes generated runs and figures.
