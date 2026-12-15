# Local PPO work

This folder contains the from-scratch PPO launcher, model and optimizer settings, benchmarks, and
analysis. The launcher imports the shared Showdown environment, rewards, masks and evaluation from
the upstream `vgc` package. Git tracks the source, settings, tests, and documentation. The folder's
`.gitignore` excludes generated runs and figures.

## Setup and opponent pools

Use the repository's [setup instructions](../docs/USAGE.md) to install the pinned dependencies and
start Showdown. The simulator and checkpoints run locally after installation. Both PPO variants train
against `bc`, `bcsp20`, and `bcsp100`. Evaluation also uses `bcsp70` on the three held-out teams,
for 12 balanced team–opponent pairs. The current shared defaults are 120 battles per evaluation
and 300 final battles.

## Smoke tests and benchmarks

Run these from the repository root after the local server is up:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile smoke
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile smoke --variant workers2 --variant narrow
```

The smoke profile collects 64 decisions and plays one battle per held-out pair at each evaluation.
Use [`ppo.toml`](ppo.toml) to edit Transformer size, optimizer settings, rollout size, worker counts,
device, and threads. Multiple `--variant` flags compose in order. Profile overrides apply last.
Use `--suffix repeat2` to distinguish repeat runs.

```bash
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile benchmark
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile benchmark --variant workers2
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile benchmark --variant workers4
```

Benchmarks collect 10,000 decisions in five rollouts. The summary excludes the first rollout
and update. `throughput.json` reports decisions per second, rollout and update time, and sampled
memory for the learner and workers. Benchmarks use the training opponent pool and skip evaluation.
Try `--variant narrow`, `--variant shallow`, or `--variant epochs5` at the best worker count.

## Short learning comparison

Run the reference and promising variants with `--profile pilot` and seeds 0 and 1. Each pilot
trains for 20,000 decisions and evaluates 48 battles at steps 0, 10,000 and 20,000, followed by
96 final battles. The main profile uses the shared 200,000-decision budget.

```bash
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile pilot --variant workers2 --variant narrow
venv/bin/python -m aarush_stuff.analyze --profile pilot
```

Run outputs default to `aarush_stuff/runs/` and analysis figures to `aarush_stuff/figures/`.
Compare held-out win rate by elapsed time and decisions played, alongside measured throughput.

## Perish-aware reward comparison

The launcher defaults to `--reward baseline`. Use `--reward perish` to select the shared
perish-aware potential. It retains the HP term and counts a trapped Pokémon with a perish counter
of 3, 2 or 1 as 0.75, 0.50 or 0.25 of a surviving Pokémon, respectively. When the trap is gone
the surviving Pokémon counts as 1 again. The potential applies to both sides. Evaluation scores
win, loss, tie and style metrics with the same definitions for both modes.

```bash
venv/bin/python -m aarush_stuff.train_ppo --env A --seed 0 --profile smoke --reward perish
```

Choose the model and worker configuration in the baseline pilots. For the main comparison,
repeat each environment and seed with both reward options and identical config and variant flags.
The reward name in the run directory distinguishes the two conditions.
