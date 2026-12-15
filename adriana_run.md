# Adriana's BC → PPO implementation and run guide

## What the experiment tests

The BC → PPO arm tests the **demonstrations** lever (hypothesis H5): if PPO starts from a policy that already
plays Perish Trap, does it keep and improve the strategy where it pays (Env A), and does fine-tuning unlearn it
where it does not (Env B)? The demonstrator is the scripted Perish pilot made deliberately mediocre, so RL has room
to beat it.

The pipeline has three steps:

1. **Demos.** The scripted `PerishPilot` with `epsilon = 0.2` (each slot's action replaced by a random legal one
   with probability 0.2) plays 800 training battles per environment. Every decision is saved as
   (observation, action mask, executed joint action) through the shared encoder.
2. **Behaviour cloning.** The PPO actor is trained to copy the demonstrator with cross-entropy over masked logits:
   `loss = −log p(a1) − log p(a2 | a1)`, i.e. `−log_prob` from the policy's `evaluate_actions`. Only actor
   parameters are optimised; the critic is left untouched.
3. **BC → PPO.** PPO starts from the BC weights. For the first 20,000 decisions only the critic learns
   (`policy.actor_grad = False`, so the actor's log-probabilities carry no gradient and PPO's update changes only
   the value network). Then the actor is unfrozen and PPO trains normally.

## Implementation map

| File | Responsibility |
|---|---|
| [`adriana_stuff/record_demos.py`](adriana_stuff/record_demos.py) | Runs the epsilon-pilot on the training teams (01–07) against the training opponent pool, saves the decisions, and evaluates the demonstrator on the held-out evaluation (the "demonstrator line"). |
| [`adriana_stuff/train_bc.py`](adriana_stuff/train_bc.py) | Behaviour cloning. Builds the exact network of Aarush's PPO (`aarush_stuff/policy.py` `TunablePolicy` with `aarush_stuff/ppo.toml`), splits whole battles into train / validation, trains the actor, saves the state dict. Optional BC-only held-out evaluation. |
| [`adriana_stuff/train_bc_ppo.py`](adriana_stuff/train_bc_ppo.py) | Aarush's PPO setup (same settings, evaluation callback `PPOEvaluation`, recorder) with two differences: loads the BC weights (strict `load_state_dict`) and the `CriticWarmup` callback. `--total-steps` overrides the budget. |
| [`adriana_stuff/run_all.sh`](adriana_stuff/run_all.sh) | Launches the 6 runs in two background lanes (`nohup`): lane 1 = A s0 → B s1 → A s2, lane 2 = B s0 → A s1 → B s2, so partial results stay balanced over environments. |

Everything else is shared code imported from `src/vgc` and `aarush_stuff/`; nothing is copied.

## Fairness with the other arms

* **Network and PPO hyperparameters:** read from `aarush_stuff/ppo.toml` (pass the same `--config` / `--variant`
  flags as Aarush's runs). The BC network is built with the same class, so the weights load with `strict=True`.
* **Reward:** `baseline` potential (as in the plan for BC → PPO).
* **Budget:** the warm-up steps count towards the same decision budget. Evaluation happens every `EVAL_FREQ`
  (10,000) steps with a constant learning rate, so runs with different total budgets can be compared at the same
  step.
* **Opponents and evaluation:** shared env, training pool `config.OPPONENT`, held-out teams 08–10 ×
  `config.EVAL_OPPONENTS`, greedy policy.
* **Demonstrator data:** recorded on the training teams only, never on the held-out evaluation teams.

## Run order

Start the server in one terminal and keep it open (`bash scripts/start_showdown.sh`). In a second terminal, from
the repo root:

```bash
# 1. Demos (about 5-8 min of battles + 3 min held-out evaluation per environment)
venv/bin/python -m adriana_stuff.record_demos --env A
venv/bin/python -m adriana_stuff.record_demos --env B

# 2. BC, 3 seeds x 2 environments (about 5-10 min each on a laptop CPU)
for x in "A 0" "A 1" "A 2" "B 0" "B 1" "B 2"; do set -- $x
  venv/bin/python -m adriana_stuff.train_bc --env $1 --seed $2 --no-eval; done

# 3. Quick check of the PPO step (64 steps, about 2 min)
venv/bin/python -m adriana_stuff.train_bc_ppo --env A --seed 0 --profile smoke

# 4. The 6 BC -> PPO runs, in the background
bash adriana_stuff/run_all.sh 100000          # steps per run; use the same budget as the other arms
tail -n 3 adriana_stuff/lane1.log adriana_stuff/lane2.log   # progress
```

A single run: `venv/bin/python -m adriana_stuff.train_bc_ppo --env A --seed 0 [--total-steps N]`.
`--no-eval` in step 2 skips the BC-only evaluation because the step-0 evaluation of every BC → PPO run measures
the same policy. Without it, `train_bc` also writes the BC-only held-out result.

Stop all runs: `pkill -f run_all.sh; pkill -f adriana_stuff.train_bc_ppo`.

## Outputs

Generated files stay out of git (`adriana_stuff/.gitignore`): demos, BC checkpoints, run directories and
their PPO checkpoints, logs.

* `adriana_stuff/demos/demos_<env>.npz`: observation (float16), action mask, executed joint action, battle index,
  outcomes. `demos_<env>.json`: demonstrator win rate on its training battles and on the held-out evaluation.
* `adriana_stuff/bc_models/bc_<env>_s<seed>.pt`: BC state dict. `.csv`: per-epoch train loss, validation loss and
  validation accuracy (both slots exactly right). `.json`: settings (+ BC-only evaluation if run).
* `adriana_stuff/runs/bcppo_<env>_baseline_s<seed>/`: common run format (`run_config.json` with the BC file and
  warm-up length, `eval.csv`, `eval_cells.csv`, `train_episodes.csv`, `diagnostics.csv` with policy entropy and
  Perish Song probability, `final_eval.csv`, `ckpt/`).

## Sanity checks and results so far (Adriana's laptop, 15 Dec)

| | Env A | Env B |
|---|---|---|
| Demonstrator, training battles (800) | 0.092 | 0.141 |
| Demonstrator, held-out (300) | 0.130 [0.097, 0.173], Perish use 0.95 | 0.040 [0.023, 0.069], Perish use 0.74 |
| BC validation accuracy (seeds 0/1/2) | 0.667 / 0.683 / 0.704 | 0.638 / 0.616 / 0.649 |
| BC → PPO at step 0 (= BC policy, seed 0, 120 battles) | 0.192 [0.131, 0.271], Perish use 1.00 | 0.075 [0.040, 0.136], Perish use 0.80 |

* With `epsilon = 0.2` per slot, a perfect copy matches both slots about 0.8² ≈ 0.64 of the time (plus
  coincidences and forced decisions), so validation accuracy of 0.62–0.70 means BC copied nearly everything
  copyable.
* The step-0 policy is close to (slightly above) the demonstrator because greedy evaluation drops the random
  actions: the BC weights loaded correctly.
* Smoke run: warm-up froze and unfroze the actor at the expected steps; evaluation and checkpoints written.

Throughput on a Surface laptop (8 cores, 3.7 GB for WSL): about 4 min per 2,000-decision PPO rollout + update, so
roughly 3.5 h of training per 100k-step run plus evaluations; two runs in parallel fit in memory.
