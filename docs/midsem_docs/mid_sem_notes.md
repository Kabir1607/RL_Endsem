# Mid-sem notes for an agent extending this work (final project)

Read this first, then `NOTES.md` (poke-env behaviour we verified), `Pokemon_RL_PPO_Spec_4v4.md` (the spec the
code implements, Sections 2, 4, 8, 9 matter most) and `results.md`. This file sums up what the code base
does, what we learned, and the mistakes to avoid. Written 2026-12-15 from the code at commit `7d591bb`.

---

## 1. What the project is

- **Question:** does *outcome variance* (inaccurate, stronger moves) change how fast and how reliably an RL
  agent learns Pokémon battles? Mid-sem is a first step; the **final** compares playing styles
  (standard vs Perish Trap) in **doubles VGC**.
- **Manipulation:** one team (Great Tusk, Moltres, Primarina, Kingambit) in two versions, `Teams/lowvar.txt`
  and `Teams/highvar.txt`. They differ only in 4 moves (Flamethrower→Fire Blast, Air Slash→Hurricane,
  Surf→Hydro Pump, Ice Beam→Blizzard). The team files are the source of truth; `src/check_teams.py`
  derives the swaps from them and asserts nothing else differs.
- **Game:** Gen 9 OU **singles**, 4v4, Tera off via a custom format `gen9ounotera`
  (`showdown-custom-formats.ts`, copied into `pokemon-showdown/config/custom-formats.ts`). Fixed lead order
  (slot 1 leads, `/team 1234`). Local Showdown server on `localhost:8000` (git submodule).
- **Opponents:** poke-env `SimpleHeuristicsPlayer` piloting 3 teams `Teams/opp_{a,b,c}.txt`, random team per
  training battle, stratified (40/40/40) at evaluation.
- **Information:** open team sheets (OTS). The agent sees full sets of both teams plus battle state.
- **Algorithms:** MaskablePPO (sb3-contrib, `src/train_ppo.py`) and a hand-written vanilla masked DQN
  (`src/DQN/`, written by the partner, MushuRam01). Both use the same env, encoder, reward, evaluation and
  recorder. 2 teams × 5 seeds × 200k decision steps per algorithm.

## 2. Results to carry forward

- PPO: 99.7–100% vs heuristic (baseline heuristic pilot ≈ 0.43) within ~50–75k steps. **No LowVar/HighVar
  difference** in AUC, threshold steps or final strength (all p > 0.1, 5 seeds, permutation tests).
- Opponents are always learned in the order A → B → C; the 2/3 plateau in the curves is "A and B solved".
- HighVar had more post-convergence collapses (1.4 vs 0.4 per run, p = 0.14): a hint, not a result.
- Policies are specialised to the heuristic: much worse vs MaxBasePower on team A (down to 0.41).
- **Why the null:** the heuristic is deterministic and exploitable. PPO found a narrow line (sac the lead,
  Kingambit Swords Dance sweep) that uses **none of the swapped moves**. If the manipulated moves are never
  clicked, the manipulation cannot matter. Swap-move usage over many battles was never measured.
- DQN main runs exist in `runs/dqn_*_s[0-4]` but are **not** in `results.md` or `figures/` (the PPO-only
  figures were made by symlinking PPO runs into a temp dir). DQN final win rate vs heuristic: LowVar
  0.991–1.000, HighVar 0.969–0.999. Unanalysed; run `src/analyze.py` over all runs before claiming anything.

**Design lessons for the final:**
1. Use an opponent that is not trivially exploitable (stochastic heuristic, mixed pool, self-play or
   frozen past checkpoints), otherwise everything hits the ceiling and only the first ~50k steps carry signal.
2. **Measure exposure to the manipulation** (how often the style-defining moves are used, how often they
   miss / succeed) from battle logs, not from requested actions. `src/baselines.py` already counts
   `swap_moves_used` / `swap_moves_missed` from logs for scripted pilots; reuse that idea.
3. Evaluate against more than the training opponent (we did random + maxbp at the end; it revealed
   specialisation).
4. 5 seeds is very few. Budget for more seeds rather than more steps if convergence is fast; run a short
   pilot first to set the budget (the 2M pilot showed 200k was plenty).

## 3. Code map (all in `src/`, flat imports, `pytest.ini` puts `src` on the path)

| Module | Role |
|---|---|
| `config.py` | **Every** constant: format, teams, γ, budget, PPO kwargs, eval sizes, account naming. Shared by both algorithms. |
| `teamsheet.py` | Parses team files into `MonSheet`s (computed stats via `poke_env.stats.compute_raw_stats`), vocabularies, opponent identification, species-keyed lookups `our_mons` / `opp_mons`. |
| `teams.py` | Opponent teambuilders: `RandomOpponentTeambuilder(seed)` (train), `StratifiedOpponentTeambuilder(n)` (eval, `restart()` before each eval). |
| `encoder.py` | `Encoder(team).embed(battle)` → 763 float32. 8 rows × 91 (ours then theirs, keyed by species) + active matchup + field. Static parts precomputed. Sizes derived from the team files at import. |
| `env.py` | `PPOSinglesEnv(SinglesEnv)` + `OTSWrapper` (mask, wait-skipping, shaped reward, `info["battle_end"]`) + `make_env(...)`. |
| `evaluate.py` | Deterministic stratified evaluation; policy is any `policy(obs, mask) -> int`. |
| `recorder.py` | `RunRecorder`: owns `runs/<run_id>/`, its own eval env, all CSVs, checkpoints, `run_config.json` (config, versions, git commit + dirty flag). Algorithm-independent. |
| `callbacks.py` | SB3 callbacks feeding the recorder; `EvalCurveCallback` stops at exactly the budget. |
| `metrics.py`, `plotting.py`, `analyze.py` | AUC, threshold step, stability, Wilson intervals; per-run plot; aggregation + output-contract validation + fairness-key checks across runs. |
| `run_batch.py` | Runs teams × seeds N at a time, one process each, refuses a dirty `src/`/`Teams/`. |
| `watch_battle.py` | Plays one battle with a checkpoint, prints probabilities, saves HTML replay. |
| `baselines.py`, `summarize_baselines.py` | Scripted pilots on our team → `baselines_summary.csv` (gives `b_team`). |
| `DQN/` | Package; entry scripts prepend `src/` to `sys.path` and import `DQN.*`. Own README and tests (`src/DQN/tests`, not discovered by default pytest; run `pytest tests src/DQN/tests`). |

Output contract per run: `run_config.json`, `eval.csv`, `final_eval.csv`, `train_episodes.csv`,
`learning_curve.png`, `ckpt/step_<n>.{zip,pt}` (ckpt, tb, logs, replays are git-ignored). `analyze.py`
validates it, so a new algorithm must write through `RunRecorder` with the same field lists.

## 4. poke-env 0.16.1 — how to use it, and the traps (verified against installed source)

Installed at `venv/lib/python3.14/site-packages/poke_env/`. **Read the installed source before trusting
docs, memory or the spec**: the spec's VERIFY items were wrong more than once.

### Environment structure
- `SinglesEnv` / `DoublesEnv` (in `poke_env.environment`) are PettingZoo-style two-agent envs: they own two
  Showdown players, `env.agent1` (us) and `env.agent2`. `SingleAgentWrapper(env, opponent_player)` turns
  it into a Gymnasium env where `opponent_player.choose_move` decides for `agent2`.
- Construct the scripted opponent with `start_listening=False`: only its `choose_move` is used; it must not
  log in itself.
- Current battle: `wrapper.env.battle1` (ours), `.battle2` (opponent's). Both have the **same
  `battle_tag`** (the room id), so never key per-side state by `battle_tag` alone.
- `reset`/`step` return obs `{"observation": embed_battle(battle), "action_mask": int8 array}`. SB3 wants a
  Box, so our wrapper returns `obs["observation"]` and keeps the mask for `action_masks()`.
- `embed_battle` and `calc_reward` are called for **both** sides. `embed_battle` must return a valid-shaped
  array for the opponent side too (we return zeros). `calc_reward` is called once per step for both
  battles and never on reset → compute reward in a wrapper from `battle1` only (we return 0 from
  `calc_reward`).
- **Never use `reward_computing_helper`**: it returns Φ(s′) − Φ(s) without γ, which is not
  potential-based shaping.

### Teams and team preview
- `SinglesEnv(team=...)` gives the **same team to both players**. Set the opponent's afterwards:
  `env.agent2.update_team(teambuilder)`. A custom `Teambuilder` with `yield_team()` gives a different team
  per battle.
- Team preview is **random by default** (`choose_on_teampreview=None` logs a warning and randomises).
  We override `env.agent1.teampreview` and `env.agent2.teampreview` with a function that sets
  `mon._selected_in_teampreview = True` for each brought mon and returns `"/team 1234"`.
- For doubles VGC with `choose_on_teampreview=True`, poke-env turns team preview into agent decisions
  (two steps of "switch" actions selecting pairs; only if `"vgc"` is in the format name). That makes
  bring-4-of-6 a learnable choice — decide deliberately whether you want that.
- `battle.opponent_team` returns only **revealed** mons once anything is revealed;
  `battle.teampreview_opponent_team` always has all of them. Team-preview Pokémon objects have
  `max_hp == 0` (HP fraction 0): treat them as unrevealed/full HP, not as fainted.
- Open team sheets on Showdown: `Player(accept_open_team_sheet=True)` + a format with OTS makes poke-env
  wait for `showteam` messages and fill sets via `_update_from_teambuilder`. We did not use this (we read
  team files directly because we know which file the opponent uses); for VGC formats it may be the cleaner
  route.

### Actions and masks
- Singles (gen 9): 26 actions. 0–5 switch to `list(battle.team.values())[i]`, 6–9 move i of
  `list(battle.active_pokemon.moves.values())[:4]`, 10–25 gimmicks (tera = 22–25). With 4-mon teams 4–5 are
  always illegal. Encoder move slots must follow `active.moves` order (= team file order; a test checks it).
- Doubles: `MultiDiscrete([107, 107])` (gen 9), one action per active slot: 0 pass, 1–6 switch,
  7 + 5·move + (target + 2) for moves with targets −2..2, +20·k for gimmicks (tera = 87–106).
  `DoublesEnv.get_action_mask(battle)` returns the two per-slot masks **concatenated** (length 214),
  which is the format MaskablePPO expects for MultiDiscrete. Per-slot masks cannot express joint
  constraints (both slots switching to the same mon, double pass): `action_to_order` raises (`strict=True`)
  or falls back to a random move (`strict=False`). Count how often this happens; consider a joint action
  space or a deterministic fix-up.
- Actions must be **numpy integers**: `action_to_order` calls `action.item()`, so a Python `int` crashes.
  Wrap with `np.int64(action)` (doubles: `np.array([a1, a2], dtype=np.int64)`).
- Keep `strict=True` during development so illegal actions raise instead of being silently replaced.
- Assert every step: mask has ≥ 1 legal action, and never-legal indices are never set (`NEVER_LEGAL` in
  `env.py`). This caught real problems.

### Step semantics
- **"Wait" requests reach the agent.** When only the opponent must act (its forced switch), `step` still
  returns: `battle1` is stale, `battle._wait` is True, mask is `[0]`, and the next action is ignored
  (`env.agent1_to_move` is False). Our wrapper loops `step(np.int64(0))` while `not agent1_to_move` so one
  agent step = one real decision. In doubles, the mask uses 0 (pass) for these.
- **Ties/forfeits come back as `truncated=True`** from `calc_term_trunc`. We set
  `terminated = battle.finished` and use `truncated` only for our own step cap (300). Getting this wrong
  makes SB3 bootstrap through finished battles.
- Gymnasium 1.x wrappers do **not** forward attributes: `Monitor(env).action_masks()` raises. Use
  `env.get_wrapper_attr("action_masks")()` (sb3-contrib does this) or keep a handle on the inner wrapper.

### Showdown accounts and the server
- Usernames: **≤ 18 characters including underscores**, or Showdown truncates them and poke-env fails with
  "Expected <name> to be logged in". See `config.account_name`.
- Every process and role needs unique names (train agent, train opp, eval agent, eval opp).
- **Never reuse a name across process launches.** If a process dies mid-battle, Showdown re-attaches the
  open battle to the next login with that name; the env then treats a half-played battle as a new episode
  or fails on reset. We append a random 4-hex `config.LAUNCH_TAG` and assert Φ(s₀) = 0 on reset.
  Restart the server before each batch to clear orphaned battles.
- Two envs (train + eval) in one process work; each has its own event-loop thread.
- `--no-security` local server; Node ≥ 22.18 for the pinned Showdown revision.
- Re-copy `showdown-custom-formats.ts` and `npm run build` after changing formats. A VGC final will need its
  own format string (Tera rules, bring-4, OTS); record it in `config.py` and match it in baselines.

### Other poke-env facts
- `SimpleHeuristicsPlayer` is deterministic except when an active mon is `None`; it supports doubles.
  `RandomPlayer` is too weak for a smoke test (untrained greedy policy already wins ~87%); use
  `MaxBasePowerPlayer`.
- Useful helpers: `poke_env.data.normalize.to_id_str`, `GenData.from_gen(9)` (`.pokedex`, `.type_chart`),
  `Move(id, gen=9)` (`base_power`, `accuracy` as a fraction, `True`-accuracy → 1.0, `priority`, `category`),
  `PokemonType.damage_multiplier(..., type_chart=...)`, `Teambuilder.parse_showdown_team` / `join_team`,
  `compute_raw_stats` (matches Showdown, checked by `tests/showdown_stats.js`).
- Side conditions: stackable hazards store the **layer count**, others store the **start turn**.
- `mon.item == GenData.UNKNOWN_ITEM` for unrevealed items; empty string means removed/consumed.
- `battle.active_pokemon` / `battle.opponent_active_pokemon` can be `None` (e.g. during forced switches);
  guard every use.

## 5. RL implementation mistakes to avoid (we hit or nearly hit each)

1. **Reward shaping:** r′ = r + γΦ(s′) − Φ(s) with **Φ(terminal) = 0** and Φ(s₀) = 0, γ imported from
   `config.GAMMA` and identical to the learner's γ. Test the **discounted** shaping sum per battle ≈ 0
   (1e-6), not the undiscounted sum. Compute it once per agent step, our side only.
2. **Opponent HP in Φ from revealed mons only** makes Φ jump when a mon is revealed. Use OTS rows with
   unrevealed = full HP, alive.
3. **Rows keyed by list position** swap features between Pokémon after switches. Key by species.
4. **Masks must be used at update time**, not just at action selection: MaskablePPO (not PPO), and in DQN
   mask the target max (`-inf` on illegal, but compute the max only on non-terminal rows to avoid
   `-inf * 0 = nan`).
5. **Evaluation must be deterministic** (`deterministic=True`, argmax over legal) and stratified over
   opponent teams, on a **separate env with its own accounts**. Evaluation steps must not count toward the
   training budget or advance the learner's RNG streams.
6. **Truncation vs termination:** time-limit truncation bootstraps; battle end does not.
7. **SB3 defaults differ from the spec** (`batch_size` 64, `ent_coef` 0.0, net 64-64): always pass every
   hyperparameter explicitly from `config.PPO_KWARGS`.
8. **Stopping at an exact budget:** `model.learn` overshoots to a rollout boundary; our callback returns
   False at exactly `TOTAL_STEPS`. The budget must be a multiple of `EVAL_FREQ` (checked).
9. **Threshold "not reached"** is NaN, never the last step.
10. **Fairness between algorithms:** shared encoder, reward, γ, net size, budget, seeds, opponents and
    evaluation imported from shared modules, never copied. `analyze.py` checks `FAIRNESS_KEYS` across runs.
11. **DQN checkpoints:** Gymnasium's `Discrete.n` is a numpy integer; convert metadata to Python ints before
    `torch.save`, because `torch.load(weights_only=True)` refuses numpy scalars.
12. **Seeds** control init, exploration and opponent-team sampling, not Showdown's battle RNG. Don't claim
    full determinism.

## 6. Experimental hygiene (how this repo works; keep doing it)

- Never change code, team files or `config.py` in the middle of a batch. A bug fix means restarting every
  affected run. `run_batch.py` refuses a dirty `src/`/`Teams/`; `run_config.json` records commit + dirty
  flag + package versions + accounts. Commit (and tag) before a batch.
- One env per process, parallelism by processes (3 at a time on the laptop; ≈1 GB RAM each; at 6 the
  Showdown server is the bottleneck). Torch: CPU, 1 thread per process.
- Long batches: `setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch ...` so a closed
  terminal or lid doesn't kill them. There is no resume; an interrupted run starts over.
- `RunRecorder` refuses to overwrite an existing run dir unless `--overwrite`. Use `--suffix smoke` for
  smoke runs so `analyze.py` ignores them.
- Before main runs, pass the spec's verification list (team diff, stats, encoder bounds/NaN, opponent
  identification, mask, reward, smoke run, eval determinism). Live tests skip if the server is down — make
  sure they actually ran (`pytest -rs`).
- `runs/` mixes PPO and DQN; to analyse one algorithm, point `analyze.py --runs-dir` at a folder of symlinks.
- Environment drift: `NOTES.md` was checked on Python 3.14.8, the DQN README on 3.12.3, the current venv is
  3.14.10 with poke-env 0.16.1. `requirements.txt` pins versions; trust `run_config.json` for what a run used.

## 7. Code style conventions in this repo

- Plain Python, no type hints, short docstrings that cite the spec section or `NOTES.md` item they
  implement. Comments explain *why* (a poke-env quirk, a spec decision), not what.
- **All constants live in `config.py`**; modules import `config` and never hard-code numbers like 4, 26,
  0.99, 200_000 or file paths. Sizes that depend on team files (row size, vocabularies, observation size)
  are computed from the files at import, never typed in.
- Flat imports from `src/` (`import config`, `from env import make_env`). Sub-packages like `DQN/` prepend
  `src/` to `sys.path` in entry scripts.
- Fail loudly: `assert`/`RuntimeError` on empty masks, illegal indices, Φ(s₀) ≠ 0, non-stratified
  evaluation, unknown opponent, wrong baseline row count. Don't add silent fallbacks.
- Algorithm-specific code stays in its own module/folder and talks to the shared pipeline only through
  `make_env`, `RunRecorder` and `policy(obs, mask) -> int`. Don't fork shared modules to change behaviour
  for one algorithm.
- CLI scripts use argparse with the module docstring as help text and include usage examples in the
  docstring. Output CSVs have fixed field lists defined once (`recorder.py`) and reused by `analyze.py`.
- Every new behaviour gets a test in `tests/` (pure tests run without a server; live ones use the
  `showdown` fixture in `tests/conftest.py`).
- Docs: plain, short sentences, numbers with their sample size and uncertainty (mean ± std over seeds,
  Wilson intervals, exact permutation tests); say what was not measured.

## 8. Things that will change for a doubles VGC final

- `DoublesEnv`, `DoubleBattle`, `MultiDiscrete([107, 107])`; per-slot actives (`battle.active_pokemon[pos]`,
  `available_moves[pos]`, `force_switch[pos]`, `trapped[pos]`). Targets matter (−2..2).
- Team preview: bring 4 of 6 and choose leads. Decide whether it is fixed (like the mid-sem) or learned.
- Encoder: per-slot active features, partner features, Perish counts (`Effect`/volatile tracking:
  check `mon.effects` for Perish Song counters and trapping effects in installed source), speed order for
  4 actives, Protect/Fake Out state, Trick Room / Tailwind (we ignored these for singles speed).
- `SinglesEnv` action→order and mask code is different; reuse nothing in `env.py` blindly. Re-verify every
  `NOTES.md` item (wait steps, tie truncation, team for both players, teampreview override, mask shape)
  against `environment/doubles_env.py` and `environment/env.py`.
- Φ can stay the same form (HP + alive, N = 4 brought), but unrevealed/unbrought mons need thought: in VGC
  the opponent brings 4 of 6, so "unrevealed = full HP" over 6 sheet mons would be wrong.
- Perish Trap's style is defined by specific moves (Perish Song, trapping abilities/moves). Log how often
  those moves are used and succeed; otherwise you risk the same null as the mid-sem.
