# Double DQN (uniform replay) and Double DQN + PER: implementation plan

Requirements: context.md Section 8 (and invariants in Section 2). Shared pieces it reuses, never copies:
`make_env`, `net.make_extractor` (VGC-Bench Transformer torso), `actions.slot2_mask`, `RunRecorder`,
`evaluate`, `config.GAMMA` and the `DDQN_*` / `PER_*` constants. Status: plan only.

## 1. What is being compared

| Run | Replay | Everything else |
|---|---|---|
| `ddqn` | uniform, n = 3 | identical |
| `ddqnper` | proportional PER (α 0.6, β 0.4 → 1.0), n = 3 | identical |

Both: Env A first (seeds 0, 1, 2), then Env B; reward **`perish`** (the perish-aware potential, `config.DDQN_REWARD`;
changed from context.md's baseline-only plan on 2026-12-15, see "Decisions"); opponent pool
`config.OPPONENT`; `TOTAL_STEPS` decision steps; evaluation every `EVAL_FREQ` through `RunRecorder`.
H2 question: does replay make Perish Trap discovery more frequent / earlier than PPO, and does PER help?

## 2. Network: branching dueling Q on the shared torso

```
s ──► PerishAttentionExtractor (d_model 256, same class/size as PPO's) ──► h (256)
h ──► V(h)            Linear(256, 1)               one state value
h ──► A_1(h), A_2(h)  Linear(256, 107) each        one advantage head per slot
Q_d(s, a) = V(s) + A_d(s, a) − mean_{a' legal_d(s)} A_d(s, a')
```

Linear heads match PPO's linear policy/value heads (`net_arch=[]`), so the parameter budget differs only
by the head sizes. The mean runs over the slot's legal actions in that state (stored masks), as context
8.1 specifies. One online and one target copy (Polyak τ = 0.005 every gradient step).

## 3. Acting and targets (masked everywhere)

* **Action selection** (training, ε-greedy per slot; evaluation, ε = 0): slot 1 = argmax of Q_1 over
  slot 1's legal actions; slot 2 = argmax of Q_2 over `actions.slot2_mask(mask, a_1)`, i.e. the same
  joint-legality rule as the PPO policy and the env. With probability ε a slot's action is replaced by a
  uniformly random action from the same masked set. Never enumerates joint actions.
  *Decision to confirm:* context 8.1 says "independent per-slot argmax + fallback"; conditioning slot 2 on
  slot 1 is the same per-branch argmax with joint-illegal choices removed, so the env's fallback (and its
  counted firings) should stay at ~0 instead of silently replacing DDQN's slot-2 choice.
* **Targets** (Double DQN, per branch d, n-step):

```
a*_1 = argmax_{a ∈ legal_1(s_{t+k})}                   Q_1^online(s_{t+k}, a)
a*_2 = argmax_{a ∈ slot2_mask(mask(s_{t+k}), a*_1)}     Q_2^online(s_{t+k}, a)
y    = Σ_{i<k} γ^i r′_{t+i} + γ^k (1 − terminated) · ½ Σ_d Q_d^target(s_{t+k}, a*_d)
loss = mean_d Huber(Q_d^online(s_t, a_{t,d}) − y)            (× importance weight w_i under PER)
```

  k = min(n, steps left in the battle). Terminated battles do not bootstrap; the 300-step truncation does
  (from the stored s_T). The `max` is taken only on non-terminal rows (no −inf · 0 = NaN, midsem lesson).
  Forced-switch requests where a slot has only `pass` legal train that branch on `pass`.
* γ = `config.GAMMA` (0.99), r′ = the env's shaped reward (`perish`: a trapped opponent with perish count k
  counts as k/4 alive in Φ; reward.py), so γ in the shaping and in the target are the same number.

## 4. Replay storage (memory is the constraint)

An observation is 7,092 floats. Storing s and s′ per transition in float32 at capacity 200k would need
≈ 11 GB per run; the laptop has 14 GB. Plan:

* **Observations stored once**, in decision order, as **float16** (2 bytes; embedding ids ≤ 955 are exact
  in float16, other features are in [−1, 1]): 200k × 7,092 × 2 B ≈ **2.8 GB per run**. Masks as bool
  (214 B), actions int16, rewards float32, flags bool.
* **n-step transitions built online**: a 3-step window per battle emits (obs index t, actions, discounted
  reward sum, bootstrap obs index or none, γ^k, perish tag). The bootstrap index points into the same
  observation table; a truncated battle's final s_T is stored as one extra row.
* `capacity = TOTAL_STEPS` (context 8.1), so nothing is ever overwritten: no ring-buffer invalidation
  logic, and the n-step references can never point at a recycled row. Asserted at start.
* Replay lives in CPU RAM; each update copies 2 × 128 rows (≈ 3.6 MB) to the GPU.
* Budget: 2 DDQN runs in parallel ≈ 6 GB + envs; 3 in parallel is tight on 14 GB.

## 5. Prioritised replay (PER arm only)

* Sum-tree and min-tree over transition indices (power-of-two arrays), proportional sampling with
  Schaul et al.'s stratified segments (one sample per equal-mass segment), vectorised over the batch.
* Priority p_i = (|δ_i| + 1e-6)^α, α = 0.6, with |δ_i| = mean over the two branches of |Q_d − y|
  (*decision to confirm*; the sum would only rescale). New transitions enter at the current max priority.
* Importance weights w_i = (N · P(i))^−β / max_{j ∈ batch} w_j (Dopamine / rlax normalisation; decided
  2026-12-15 after a smoke run showed the buffer-max version gives mean weight 0.007, i.e. a ~100× smaller
  effective learning rate than the uniform arm); β linear 0.4 → 1.0 over `TOTAL_STEPS`.
* Same n = 3, batch, lr, τ, ε schedule, learning start, budget as the uniform arm.

## 6. Perish tagging (analysis only, H2 mechanism)

The env already returns `info["perish_related"]` (Perish Song chosen this step, or any active Pokémon has
a counter). Stored per transition; never used by sampling or the loss. Logged every 1,000 steps:
share of perish transitions in the buffer, and mean share in the sampled batches. Under uniform replay
the two match in expectation; under PER the gap is the measurable effect of prioritisation on Perish data.

## 7. Training loop and logging

```
seed_everything(seed); env = make_env(env, "train", seed, arm=...); rec = RunRecorder(arm, env, "perish", seed)
rec.write_run_config(hyperparameters, train_env=env)
evaluate at step 0
for step in 1..TOTAL_STEPS:
    a = act(obs, mask, ε(step));  obs', r', term, trunc, info = env.step(a)
    replay.add(...)  (n-step window, perish tag);  on battle end: rec.episode_end(step, info["battle_end"])
    if step > DDQN_LEARNING_STARTS: one gradient step (batch 128), soft target update; PER: update priorities
    every 1,000 steps: rec.log_scalars(loss, q_mean, target_mean, grad_norm, ε, β, buffer size, perish shares,
                                      max priority, mean IS weight, steps/s)
    every EVAL_FREQ: rec.evaluate(step, greedy_policy_fn, save_checkpoint)
rec.final(TOTAL_STEPS, greedy_policy_fn); rec.close()
```

* `q_returns.csv` per battle: max Q at the first decision vs the realised discounted return (overestimation
  diagnostic, kept from the midsem DQN).
* Checkpoints: `torch.save` of online weights + plain-Python metadata (numpy ints converted; midsem lesson:
  `weights_only=True` loading refuses numpy scalars).
* RNGs: `seed_everything(seed)` for torch/numpy/random; separate `np.random.default_rng` streams for
  exploration and replay sampling. CUDA kernels are not bitwise deterministic; recorded, not claimed.
* Fail loudly: non-finite Q, target or loss; an empty legal set on a non-terminal row; capacity overflow.
* CLI: `python -m vgc.ddqn.train --env A --seed 0 [--per] [--profile smoke] [--overwrite] [--device cuda]`.
  Run ids `ddqn_A_perish_s0`, `ddqnper_A_perish_s0` (`--reward baseline` gives `..._baseline_...`); account
  prefixes `ddqn`, `dper`.

## 8. Files

```
src/vgc/ddqn/
  model.py     BranchingDuelingQ(torso + V + A_1 + A_2), masked dueling mean
  replay.py    ObsTable (float16, write-once), NStepWindow, UniformReplay, PrioritizedReplay + SumTree/MinTree
  agent.py     select_actions (masked, slot-2 conditioned, ε), double_q_targets, update, soft_update
  policy.py    save/load checkpoint, greedy policy_fn for evaluation
  train.py     CLI + loop above
tests/test_ddqn.py, tests/test_ddqn_live.py
```

## 9. Tests (context 11.7–11.9) before any real run

1. Masked argmax never returns an illegal index, in selection and in the target, incl. slot-2
   conditioning and rows with a single legal action.
2. Dueling mean is over legal actions only (illegal advantages do not move Q).
3. n-step returns by hand on a toy episode: mid-battle (k = 3), the last two steps (k = 2, 1, no
   bootstrap on termination), a truncated battle (bootstraps from the stored s_T), two consecutive
   battles (no leakage across the boundary).
4. Target values by hand on a tiny network with fixed weights (Double-Q: online argmax, target value).
5. Sum-tree: totals after updates; sampling frequencies on a toy buffer match priorities (χ² test,
   fixed seed); IS weights against the formula; new items at max priority; β schedule endpoints.
6. Perish tag stored and never changes sampling probabilities in the uniform arm.
7. Checkpoint round-trip; same observation → same greedy action (test 9).
8. Live smoke (server): 500 steps with learning start 100, both arms, through `RunRecorder`; files written,
   fallback count 0.

## 10. Throughput and the sanity check

* **Benchmark first** (`bench_env.py`-style): env alone, env + acting on GPU vs CPU, env + one gradient step
  per env step (batch 128) on the RTX 3050. Measured so far: env ≈ 80–98 steps/s; Transformer inference
  per single observation ≈ 73 steps/s CPU / 48 GPU (inside evaluation). A gradient step on the GPU is
  expected to cost ~10–20 ms, i.e. ≈ 30–45 steps/s overall, ≈ 1.3–2 h per 200k-step run plus ≈ 4 min of
  evaluation. This decides whether `TOTAL_STEPS = 200_000` stands (invariant 6: any cut applies to all arms).
* **Sanity check (8.3)** before any Perish comparison: a 50k-step uniform run in Env A, then greedy
  evaluation against `random` and `maxbp` opponents (and the pool). It must clearly beat both (Wilson
  intervals above 0.5 and above the untrained step-0 policy). If not: debug masks and targets, don't
  report H2.

## 11. Order of work

1. `model.py`, `replay.py` (+ sum-tree), `agent.py` with the pure tests 1–7.
2. `train.py` + `policy.py`; live smoke test 8; throughput benchmark → confirm `TOTAL_STEPS`.
3. Sanity check (50k, Env A, uniform).
4. Env A uniform seeds 0, 1, 2; PER seeds 0, 1, 2 (2 runs in parallel on this laptop); then Env B.

## Decisions

1. **Decided (2026-12-15):** slot 2's argmax is conditioned on slot 1 (`actions.slot2_mask`), in acting
   and in the Double-Q target.
2. **Decided (2026-12-15):** PER priority from the mean of the two branches' |δ|.
3. **Decided (2026-12-15): float16.** float32: 200k × 7,092 × 4 B ≈ 5.7 GB replay + ≈ 1.5–2 GB process
   ≈ 7.5 GB per run, one run at a time. float16: ≈ 2.8 GB replay; measured on 177 real observations:
   embedding ids exact, 2.5% of values change, max absolute error 2.4e-4 (mean 1.7e-6).
4. **Decided (2026-12-15):** acting on the GPU copy (≈ 0.9 ms per observation, same as CPU).
5. **Decided (2026-12-15):** PER importance weights normalised by the batch maximum (see Section 5).
6. **Decided (2026-12-15):** fp32 training. Measured on the RTX 3050: one update (batch 128) 24.7 ms fp32,
   23.5 ms TF32, 21.8 ms `torch.compile`, 17.6 ms bf16 autocast; with the env (≈ 11 ms) and acting
   (≈ 1 ms) a run did ≈ 25 steps/s.
7. **Decided (2026-12-15): reward `perish`** for the DDQN runs (perish-aware potential, k/4 for a trapped
   opponent with perish count k). Taken after the 50k baseline-reward sanity run (`runs/ddqn_A_baseline_s0_sanity`):
   training win rate rose 0.2% → 4.3% and 70% of wins came from perish knock-outs, but held-out evaluation and
   play against `random`/`maxbp` did not improve. H2's like-for-like PPO comparison becomes the
   "PPO + perish-aware potential" arm. A live test checks Φ_perish − Φ_baseline = ½·Σ(k/4 − 1)/N exactly.
8. **Speed-ups (2026-12-15), same algorithm:**
   * the update never synchronises with the CPU: Double-Q targets with fixed shapes (terminal rows get a dummy
     legal set and a zero bootstrap weight instead of boolean indexing), fused Adam, one `_foreach_lerp_` for
     the soft target update, diagnostics and the NaN check read from the GPU only every `log_freq` steps;
   * batches are copied through pinned host buffers with non-blocking copies;
   * the update is launched before the env step, so the GPU computes it while the CPU steps the battle (the
     batch is drawn just before the newest transition is added; PER priorities are read after the env step);
   * attention uses PyTorch's plain-math kernel (same computation; the default "efficient" kernel is built for
     long sequences, ours have 13 tokens).
   Measured: ≈ 37–38 steps/s while learning for both arms (was ≈ 25; the sanity run had 16–18), so ≈ 1.5 h per
   200k-step run plus ≈ 7 min of evaluations. Two runs in parallel share the GPU: ≈ 22–24 steps/s each,
   ≈ 46 steps/s in total (×1.2), i.e. ≈ 15 h for all 12 main runs two at a time vs ≈ 18 h one at a time.
   Tried and not kept: `torch.compile` (incl. CUDA graphs, 18.3 ms/update: graph breaks), one merged online
   forward over [s; s′] (28.5 ms: the update is GPU-bound, not launch-bound), bf16 (precision).
