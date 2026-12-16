# Context: Kabir's portion of the Poke-RL final (Perish Trap in VGC doubles)

This file gives an LLM coding agent everything it needs to implement Kabir's part of the project without other context. It covers the study (Section 1), the fixed experimental design (Section 2), what to build, in order (Sections 3–9), the interfaces teammates depend on (Section 10), verification tests (Section 11), pitfalls (Section 12) and the schedule (Section 13).

Words in **MUST / MUST NOT** are hard requirements. Items marked **VERIFY** have not been checked against the installed library versions: read the installed source (and its `examples/`), confirm, and record the answer in `NOTES.md` before relying on it. Never guess an API.

---

## 1. The study in one page

**Research question.** Which RL methods learn a delayed, sequence-dependent strategy (Perish Trap) when it pays off, and drop it when it does not?

**Perish Trap.** Our Gothitelle has the ability Shadow Tag: while it is on the field, opposing Pokémon cannot switch out (Ghost types are immune; another Shadow Tag user is immune). Our Gengar uses Perish Song: every Pokémon on the field, ours included, gets a perish counter that shows 3, 2, 1, 0 over the following turns and faints at 0 unless it switches out first. Protect does not block Perish Song; the ability Soundproof does. The winning sequence: trap → sing → stall (Protect, attacks) → at count 1 switch our own Pokémon out (they are not trapped) → the opponents faint. The payoff arrives 3–4 turns after the key action and only if the whole sequence is completed, which makes it a hard exploration and credit-assignment problem.

**Design.** Two environments (opponent pools) × four arms × seeds, all piloting the same team in Gen 9 VGC doubles via VGC-Bench.

| Environment | Opponents | What a good agent should do |
| --- | --- | --- |
| A: Perish favoured | No Ghost types, no pivot or forced-switch moves, no Sucker Punch, no Taunt/Encore, no Soundproof, no escape items | Learn Perish Trap and keep it |
| B: Perish countered | Each team has ≥ 2 counters (Ghost types, pivots, Sucker Punch, Taunt/Encore, Soundproof) | Drop Perish Trap and attack instead |

| Arm | Lever | Owner |
| --- | --- | --- |
| PPO from scratch | Nothing added (baseline) | Aarush |
| PPO + perish-aware potential | Reward design | Aarush |
| BC → PPO | Demonstrations from Kabir's scripted Perish pilot | Adriana |
| **Double DQN (uniform replay; PER if time)** | Memory of rare successes | **Kabir** |

**Hypotheses that Kabir's work serves.**

* **H1 (precondition, Kabir):** In Env A the scripted Perish pilot wins clearly more than the scripted attack pilot; in Env B the reverse. If H1 fails, nothing else can be interpreted.
* **H2 (Kabir, exploratory):** Replay lets DDQN discover Perish Trap in Env A more often/earlier than PPO; PER helps further. Caveat: PER prioritises surprise (TD error), not success, so dice noise may blunt it. No published DDQN results exist for VGC doubles.
* **H6 (Aarush runs it, Kabir implements the reward):** The perish-aware potential closes most of the gap between PPO and the other arms in Env A without increasing Perish use in Env B at convergence.

**The presentation is on 16 Dec and must show results.** Kabir is on the critical path: every arm waits on the simulator, the teams and the shared modules.

---

## 2. Experimental invariants (MUST hold for every run of every arm)

1. The only differences between runs are: arm, environment (A/B), reward condition (baseline/perish-aware), seed. Code, step budget, network size, opponents, encoder and evaluation are identical.
2. **Format:** the Gen 9 VGC format VGC-Bench supports. All team files validate for both `gen9vgc2024regg` and `gen9vgc2025regi`. **VERIFY** which one VGC-Bench uses by default and record it as `config.BATTLE_FORMAT`.
3. **Team:** our 4-Pokémon team in fixed order; team preview always brings all 4 in file order; slots 1–2 (Gothitelle, Gengar) lead.
4. **Tera is masked for both sides** (never chosen; if the opponent class could terastallize, disable it). No other gimmicks exist in Gen 9.
5. **One step = one decision request for both slots** (a joint action). Forced-switch requests after a faint are extra steps with no new turn.
6. **Budget:** `TOTAL_STEPS = 200_000` per run unless the throughput benchmark (Section 4.4) shows it cannot finish; any reduction applies to every arm.
7. **Opponents:** VGC-Bench's heuristic agent piloting a team drawn uniformly per battle from the environment's **training** list. Evaluation uses the **held-out** list, stratified (equal battles per team, fixed order).
8. **Train/eval split:** teams 01–07 of each environment for training; 08–10 held out for evaluation.
9. **Seeds:** the same seed list for every arm (PPO-family: 0, 1, 2; DDQN: 0, 1, 2 if time, else 0, 1). Seed `random`, `numpy`, `torch` from one value. Seeds do not control Showdown's battle RNG.
10. **Network size:** every arm uses the same feature extractor and hidden sizes (Section 8.2). **VERIFY** what VGC-Bench's PPO policy uses and match it.
11. Shared modules (env wrapper, encoder, config, reward, evaluation, style logger) are imported by every arm, never copied.
12. Never change code, teams or config in the middle of a batch. A bug fix means restarting every affected run. Every run records the git commit hash.

---

## 3. Inputs already available

* **Midsem repository** (singles PPO study). Reuse its patterns: `src/config.py`, `src/teamsheet.py`, `src/encoder.py`, `src/env.py`, `src/callbacks.py`, `src/evaluate.py`, `src/recorder.py`, `src/metrics.py`, `src/plotting.py`, `src/analyze.py`, `src/run_batch.py`. The midsem reward (`calc_reward` with γΦ(s′) − Φ(s), Φ(terminal) = 0) and its shaping check are the reference implementation. Partner DQN code (singles) is in `src/DQN/`.
* **Team files** (`perish_study_teams.zip`), all validated with Showdown's own validator for Reg G and Reg I:
  * `Teams/ours/ours_perish_trap.txt`: Gothitelle (Shadow Tag; Psychic, Protect, Helping Hand, Trick Room), Gengar (Focus Sash; Perish Song, Protect, Shadow Ball, Sludge Bomb), Incineroar (Intimidate; Fake Out, Parting Shot, Knock Off, Flare Blitz), Amoonguss (Regenerator; Spore, Rage Powder, Pollen Puff, Protect).
  * `Teams/env_a/A01…A10_*.txt`, `Teams/env_b/B01…B10_*.txt`: four Pokémon each.
  * `scripts/teams.py` (generator), `scripts/validate.js` (legality + environment-rule checks), `scripts/smoke.js` (one random battle per team). Run `node scripts/validate.js Teams` after any team edit.
* **VGC-Bench** (Angliss et al., AAMAS 2026): poke-env doubles environment integrated with PettingZoo, heuristic/BC/self-play baselines. Repository: github.com/cameronangliss/vgc-bench.

---

## 4. Step 1 — VGC-Bench and Showdown setup (Gate 1: Mon night, at worst Tue morning)

### 4.1 Install

* Local Showdown server per laptop (`node pokemon-showdown start --no-security`), Node ≥ 22.
* VGC-Bench and its pinned poke-env; Python 3.11/3.12. Pin every version in `requirements.txt`, identical on all three laptops.

### 4.2 VERIFY before writing code (answers go in `NOTES.md`)

1. Which battle format VGC-Bench uses by default and how to set ours; that our 4-Pokémon teams load in it.
2. The doubles action space: per-slot action count and index layout (poke-env Gen 9 doubles is expected to be ~107 per slot: pass, switches, 4 moves × 5 targets, gimmick variants). How `get_action_mask` (or equivalent) exposes per-slot legality.
3. How VGC-Bench wraps the env for single-agent training against a fixed opponent (e.g. a PettingZoo → Gymnasium single-agent wrapper) and what `reset`/`step` return (raw observation or a dict with masks).
4. How to reach the live `battle` object from the wrapped env (needed for masks, reward and metrics).
5. Whether the reward hook is called exactly once per agent step and not on reset.
6. The class names of VGC-Bench's heuristic opponents and of any released trained baselines (Aarush evaluates the latter as a stronger opponent).
7. How poke-env exposes perish counters (expected `Effect.PERISH3/2/1/0` in `pokemon.effects`) and trapping state; whether `battle.opponent_team` holds all 4 opponents from team preview (open team sheets) or only revealed ones.
8. How team preview is answered; how to force "bring all 4 in file order" for both sides.
9. How to mask Tera for our side, and how to stop the heuristic opponent from terastallizing.

### 4.3 Environment wrapper (`src/vgc/env.py`)

```python
make_env(env_name: str,        # "A" or "B"
         split: str,           # "train" (teams 01-07, uniform random per battle) or "eval" (08-10, stratified)
         seed: int,
         role: str,            # used to build unique Showdown usernames, <= 18 chars (VERIFY limit)
         reward: str = "baseline",  # "baseline" | "perish"
         opponent: str = "heuristic") -> gymnasium.Env
```

* Observation: VGC-Bench's observation plus the additions in Section 5, as one fixed-length `float32` vector (or VGC-Bench's structure, if its PPO consumes that; then the additions go in as extra features). Bounds declared.
* Action: per-slot discrete actions as a `MultiDiscrete` (one dimension per slot), with a per-slot boolean mask exposed the way VGC-Bench/sb3-contrib expect (`action_masks()` method or `ActionMasker`).
* **Joint-legality fallback:** per-slot masks cannot express joint constraints (both slots switching to the same bench Pokémon; illegal combos on forced-switch turns). Resolve with one deterministic rule in the order conversion (e.g. if slot 2 picks the same switch target as slot 1, replace slot 2's action with its highest-priority legal alternative: first legal move in move order, else pass). Count every firing; log `fallback_count` per battle.
* Tera actions always masked. Assert every per-slot mask has ≥ 1 legal entry on every request.
* Per-battle bookkeeping keyed by `battle.battle_tag`, cleaned at battle end.
* Safety truncation at 300 steps with `truncated=True`; log how often (expected never).
* Wrap with SB3 `Monitor`.

### 4.4 Throughput benchmark (`src/vgc/bench_env.py`)

Random legal actions vs the heuristic, 2,000 steps, 1, 2 and 3 parallel processes. Report steps/s. Decide whether 200k steps × (runs per laptop) fits by Tue evening; if not, lower `TOTAL_STEPS` uniformly and record the decision in `NOTES.md`.

---

## 5. Step 2 — Encoder additions (`src/vgc/encoder.py`)

Add to VGC-Bench's observation, for every Pokémon row (ours and opponents', keyed by species, never by list position):

| Feature | Encoding |
| --- | --- |
| Perish counter | one-hot {none, 3, 2, 1} |
| Trapped (cannot switch) | 0/1, computed as in Section 7.2 |
| Protect used last turn | 0/1 (consecutive Protect fails) |
| Active slot | one-hot {bench, slot 1, slot 2} |

And field features: Trick Room turns remaining ÷ 5, Tailwind turns per side ÷ 4, turn ÷ 30 (clipped). Keep every feature in [0, 1] (boosts in [−1, 1]). Static parts cached per `battle_tag`.

Tests: fixed length, no NaN/inf, within bounds; after Perish Song the counters of all four actives show 3, then 2, then 1 on successive turns; switching a Pokémon out clears its counter.

---

## 6. Step 3 — Scripted pilots (`src/vgc/pilots.py`)

Two scripted players for our team. **They MUST be identical except for the Perish line**, so H1 compares strategies, not script quality. Both share one `attack_choice(battle, slot)` function.

### 6.1 Shared attack rule

For an active Pokémon, score every legal (damaging move, target) pair as `base_power × STAB(1.5) × type_effectiveness × accuracy`, counting spread moves at 0.75 per target and summing over targets; pick the maximum; tie-break by move order then target order. Status moves are never chosen by this rule, except: Incineroar uses Fake Out on turn 1 against the opposing active with the higher attack stat. Never Protect, never switch unless forced. Gengar never uses Perish Song under the attack rule. Forced switches: send the first non-fainted bench Pokémon in file order.

### 6.2 Attack pilot

Uses only 6.1.

### 6.3 Perish pilot (state machine per battle)

Track perish counters from the battle state. Phases:

1. **SETUP** — Gothitelle and Gengar both active, and no opposing active has a perish counter: Gengar uses **Perish Song**; Gothitelle uses **Protect** (if it did not Protect last turn, else attack rule).
2. **STALL** — opposing actives have counters 3 or 2: each of our actives uses Protect if it did not Protect last turn, otherwise the attack rule. Gothitelle MUST NOT switch (that ends the trap).
3. **ESCAPE** — our perish-counted actives have counter 1: switch each of them to a non-fainted bench Pokémon without a counter (Incineroar first, then Amoonguss). If no bench is available, use the attack rule.
4. **CLEANUP** — otherwise: attack rule. If Gothitelle and Gengar are both active again with no counters and an opposing active has no counter, return to SETUP (Perish Song has 5 PP; stop when PP is 0).
5. **Fallback** — if Gothitelle or Gengar faints before the song lands, switch to the attack rule for the rest of the battle.

Forced switches in the Perish pilot: prefer bringing back Gothitelle and Gengar when neither has a counter; else first bench in file order.

### 6.4 Demonstrator mode (for Adriana's BC arm)

Both pilots take `epsilon: float = 0.0`: with probability ε per slot per request, replace the scripted action with a uniformly random legal action. Adriana chooses ε so the demonstrator is mediocre (e.g. 0.15–0.25). The pilot must also expose `last_action_indices` (per-slot action indices in the env's action space) so demos can be logged as (observation, action, mask) through the shared encoder. **The pilots MUST be runnable inside the shared env** (as the policy that chooses actions in `step`) as well as as poke-env players.

---

## 7. Step 4 — H1 and the reward potentials

### 7.1 H1 runs (`src/vgc/h1.py`, Gate 2: Tue morning)

For each environment and pilot: ≥ 1,000 battles (≥ 100 per opponent team across all 10 teams, stratified). Output `results/h1.csv` with: env, pilot, opponent team, battles, wins, losses, ties, win rate, Wilson 95% low/high, mean turns, Perish Song uses per battle, perish-faint share of wins, sequence completion rate. Plus `figures/h1.png`: grouped bars (Env A, Env B) × (Perish, attack) with Wilson intervals.

**Gate decision:** H1 holds if the Perish pilot's win rate exceeds the attack pilot's in Env A and the reverse in Env B, with non-overlapping Wilson intervals. If not, retune the opponent pools **once** (first suspects in Env A: teams with strong Dark/Bug attackers that KO Gothitelle: A06 Volcarona, A07 Tyranitar, A08 Hydreigon, A09 Kingambit), re-validate with `scripts/validate.js`, rerun. If it still fails, freeze and report H1's failure as a finding.

### 7.2 Potentials (`src/vgc/reward.py`), imported by every arm

Reward at every step: `r′ = r + γ·Φ(s′) − Φ(s)`, `Φ(terminal) := 0`, `Φ(s₀) = 0`, `γ = config.GAMMA` (MUST equal every algorithm's γ). Terminal `r` = +1 win, −1 loss, 0 tie, on the final step only. **MUST NOT** use poke-env's `reward_computing_helper` (no γ). State keyed by `battle_tag`. Record the per-battle discounted shaping sum (must be 0 within 1e-6).

N = 4. For each side, using all 4 Pokémon from the open team sheet (unrevealed = full HP, alive):

```
Baseline:      Φ = 0.5·(HP_ours − HP_opp)/N + 0.5·(alive_ours − alive_opp)/N
Perish-aware:  Φ = 0.5·(HP_ours − HP_opp)/N + 0.5·(life_ours − life_opp)/N
               life_side = Σ over non-fainted Pokémon of ℓ(p)
               ℓ(p) = k/4 if p has perish counter k ∈ {3,2,1} AND p is trapped, else 1
```

`p` is **trapped** if it is active, the other side has an active Pokémon with Shadow Tag, `p` is not Ghost-type, and `p` does not itself have Shadow Tag. (Our own Pokémon are never trapped by these opponents, so their ℓ stays 1.) Both potentials are policy-invariant; no arm ever receives a bonus for using Perish Song or for perish KOs. Selected by `make_env(..., reward=...)`.

---

## 8. Step 5 — Double DQN (`src/vgc/ddqn/`), starts only after Gate 2

### 8.1 What it must do

* **Double DQN:** select the next action with the online network, evaluate it with the target network.
* **Action branching** for the two slots (Tavakoli et al. 2018): one shared torso, one dueling head per slot, `Q_d(s, a_d) = V(s) + A_d(s, a_d) − mean_{legal a} A_d(s, a)`. Never enumerate joint actions.
* **Targets** (per branch d, n-step, masked):

```
a*_d   = argmax_{a ∈ legal_d(s_{t+n})} Q_d^online(s_{t+n}, a)
y      = Σ_{i<n} γ^i r′_{t+i}  +  γ^n (1 − done) · (1/D) Σ_d Q_d^target(s_{t+n}, a*_d)
loss   = mean_d Huber(Q_d^online(s_t, a_{t,d}) − y)      (× importance weights under PER)
```

  `D = 2` slots. Illegal actions are masked (−∞) in **both** the action-selection argmax and the target argmax; store next-state masks in the buffer. On forced-switch requests where a slot has only "pass" legal, its branch still trains on the pass action.
* **Exploration:** ε-greedy per slot over legal actions only; ε linear 1.0 → 0.05 over the first 25% of `TOTAL_STEPS`. Evaluation is greedy (ε = 0).
* **Replay:** n-step (n = 3; MUST be the same in uniform and PER runs), capacity = `TOTAL_STEPS`, learning starts after 5,000 steps, one gradient step per environment step, batch 128, Adam lr 1e-4, gradient clipping at 10, target network soft update τ = 0.005. These are defaults, not tuned; record them in `config.py` and do not tune per arm.
* **PER (only if uniform DDQN is learning by Tue midday):** proportional prioritisation, priority `(|δ| + 1e-6)^α` with α = 0.6, importance weights with β annealed 0.4 → 1.0 over the run, new transitions inserted at max priority, sum-tree storage. Same everything else.
* **Perish tagging for analysis only:** each stored transition gets a boolean `perish_related` (Perish Song used this step, or any active has a perish counter). It MUST NOT affect sampling or loss; it is logged to measure the share of Perish transitions in each sampled batch (H2 mechanism).

### 8.2 Network

Same feature extractor and hidden sizes as the PPO arms (invariant 10). If VGC-Bench's PPO uses its Transformer encoder, the DDQN torso MUST be that same module class and size; the dueling heads replace the policy/value heads.

### 8.3 Sanity check before any Perish comparison

In Env A, DDQN (baseline reward) MUST clearly beat a random legal player and a max-base-power player after a short run (e.g. 50k steps). If it does not, do not report H2; debug masking and targets first.

### 8.4 Runs

Env A first (seeds 0, 1, then 2), then Env B if time. ~~Baseline reward only (H6 is PPO-only).~~ **Amended 2026-12-15:** DDQN uses the perish-aware potential (Section 7.2, `reward="perish"`, `config.DDQN_REWARD`), decided after the 50k baseline-reward sanity run; H2's like-for-like PPO comparison is therefore the "PPO + perish-aware potential" arm. Uniform replay before PER. Output in the common run format (Section 9).

---

## 9. Common run format and evaluation (shared with teammates)

Reuse the midsem `recorder.py` / `callbacks.py` / `evaluate.py` patterns.

* `runs/<arm>_<env>_<reward>_s<seed>/` with `run_config.json` (every config value, git commit, library versions), `eval.csv`, `train_episodes.csv`, `final_eval.csv`, `learning_curve.png`, `ckpt/`.
* Evaluation callback at step 0 and every `EVAL_FREQ = 10_000` steps: greedy policy, `N_EVAL = 90` battles stratified over the 3 held-out teams (30 each), Wilson 95% intervals; final evaluation at the end with 300 battles (100 per held-out team).
* `eval.csv` columns: `run_id, arm, env, reward, seed, step, battles_trained, eval_n, wins, losses, ties, win_rate, wilson_low, wilson_high, wr_by_team (one column per held-out team), perish_use_rate, perish_win_share, seq_completion_rate, mean_len_steps, mean_len_turns, fallback_rate, wall_time_s`.
* `train_episodes.csv`: `step, battle_idx, opp_team, outcome, len_steps, len_turns, disc_shaping_sum, ep_return_shaped, perish_song_used, perish_faints, fallback_count`.
* Style metrics come from Aarush's shared logger (`src/vgc/style_metrics.py`); if it is not ready, implement the definitions below behind the same function names and hand it over:
  * `perish_use_rate`: fraction of battles where our Gengar used Perish Song at least once.
  * `perish_win_share`: fraction of wins in which ≥ 1 opposing Pokémon fainted from a perish counter.
  * `seq_completion_rate`: fraction of Perish Song uses followed by our perish-counted actives switching out before fainting while ≥ 1 opponent faints from the count.
  * `discovery_step`: first evaluation step at which `perish_use_rate ≥ 0.5` for 2 consecutive evaluations; NaN ("never") otherwise.

---

## 10. What teammates need from Kabir (deliver at Gate 1)

* `src/vgc/config.py`: `BATTLE_FORMAT, GAMMA, N_TEAM=4, TOTAL_STEPS, EVAL_FREQ, N_EVAL, N_FINAL_EVAL, TEAM_PATHS, TRAIN_TEAMS, EVAL_TEAMS, SEEDS, NET_ARCH, DDQN_*`.
* `src/vgc/env.py` with `make_env(...)` as in 4.3; `src/vgc/encoder.py`; `src/vgc/reward.py`.
* `src/vgc/pilots.py` with `PerishPilot(epsilon)` and `AttackPilot(epsilon)` usable inside the env (Adriana logs demos from `PerishPilot`).
* `src/vgc/evaluate.py` with `evaluate(policy_fn, env_name, n, stratified=True) -> dict` (policy_fn maps (obs, mask) → per-slot actions).
* A one-page `docs/USAGE.md`: create the env, read observations and masks, step with a policy, log metrics, run an evaluation, run several processes with unique usernames.

---

## 11. Verification (all MUST pass before main runs)

1. `node scripts/validate.js Teams` passes (legality for Reg G and Reg I; Env A has no counters; every Env B team has ≥ 2).
2. Every team file loads in VGC-Bench's format; team preview brings all 4 in file order for both sides; our leads are Gothitelle + Gengar.
3. Masks: every request has ≥ 1 legal action per slot; Tera indices never legal; fallback fires rarely (report the rate).
4. Encoder: 20 battles, fixed length, no NaN/inf, within bounds; perish counters and trapped flags match the battle log.
5. Reward: terminal step carries ±1/0 with the right sign; per-battle discounted shaping sum = 0 within 1e-6 for **both** potentials; |shaping per step| ≤ 2.
6. Pilots: in 20 Env A battles the Perish pilot uses Perish Song in ≥ 90% of battles where Gothitelle and Gengar survive turn 1, and its ESCAPE phase switches out at counter 1 (check logs). The attack pilot never uses Perish Song or Protect.
7. DDQN: unit test that masked argmax never returns an illegal index (selection and target); n-step returns computed correctly across episode ends; PER sum-tree sampling proportions match priorities on a toy buffer.
8. DDQN sanity check of 8.3.
9. Determinism: same checkpoint, same observation → same greedy action.

---

## 12. Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Rows keyed by list position | Features jump between Pokémon after switches | Key by species |
| γ in reward ≠ algorithm γ | Shaping no longer potential-based | Both import `config.GAMMA` |
| Φ(terminal) not 0 | `disc_shaping_sum` ≠ 0 | Check the finished branch |
| Opponent HP from revealed Pokémon only | Φ jumps on reveal | Use all 4 sheet Pokémon (unrevealed = full) |
| Mask only at action selection in DDQN | Inflated Q-values, unstable learning | Mask the target argmax too; store next masks |
| Joint argmax over both slots | Action space explodes | Branching heads, independent per-slot argmax + fallback |
| Pilots differ beyond the Perish line | H1 compares script quality, not strategy | One shared `attack_choice` |
| Gothitelle switching during STALL | Trap breaks, opponents escape | Pilot never switches Gothitelle before ESCAPE |
| Same Showdown username in two processes | Battles cross runs or hang | Unique names per process and role |
| Evaluating on training teams | Overstated win rates | Held-out teams 08–10 only |
| Tuning DDQN hyperparameters per environment | Unfair comparison | Fixed defaults in `config.py` |
| Editing teams mid-batch | Silent observation change | Never; restart all runs |

---

## 13. Schedule and cut order

1. **Mon night (Gate 1):** VGC-Bench + Showdown on all laptops; VERIFY list answered; `config.py`, env wrapper, encoder additions, reward, evaluation, `USAGE.md` pushed; throughput measured.
2. **Tue early morning:** pilots; H1 battles launched.
3. **Tue morning (Gate 2):** H1 decision (retune once if needed); config frozen; Adriana starts demo generation.
4. **Tue late morning–afternoon:** DDQN implementation, unit tests, sanity check; then Env A runs (uniform replay).
5. **Tue midday check:** if uniform DDQN is learning, add PER runs; else skip PER.
6. **Tue evening:** Env B DDQN runs if time; aggregation with the team.
7. **Wed 16 Dec:** figures and slides (Kabir presents setup, H1, reward design and DDQN).

**Cut order if time runs out:** PER → DDQN in Env B → DDQN entirely → third seed. Never cut Gate 1 deliverables, H1 or the reward module: the other arms depend on them.

---

## 14. References

* VGC-Bench: Angliss, Cui, Hu, Rahman, Stone (AAMAS 2026), arXiv 2506.10326.
* Double DQN: van Hasselt, Guez, Silver (AAAI 2016). Prioritised replay: Schaul et al. (ICLR 2016). Action branching: Tavakoli, Pardo, Kormushev (AAAI 2018). Potential-based shaping: Ng, Harada, Russell (ICML 1999). (Cited from memory.)
* Mechanics: Bulbapedia, "Perish Song (move)" and "Perish Trap".