# Implementation plan: Kabir's part of the Perish study

Source of requirements: `context.md`. Midsem code reused from `../Mid_Sem/src` (ported, not imported).
This file records the decisions taken before implementation and the order of work. Findings that
come from reading or running library code go in `NOTES.md` as they are confirmed.

## Decisions (2026-12-15)

| Topic | Decision |
|---|---|
| Python | 3.13 (VGC-Bench's tested version), venv via `uv` in `venv/` |
| VGC-Bench | Git submodule `third_party/vgc-bench` pinned at `bb493b6` (last commit supporting Reg G/I; HEAD supports only Champions formats). Not pip-installed: only `vgc_bench/src/{policy_player,policy,utils,teams}.py` are imported (no open-spiel/transformers/imitation) |
| poke-env | VGC-Bench fork, branch `vgc-bench`, pinned at commit `379a046` |
| Showdown | VGC-Bench's fork (`cameronangliss/pokemon-showdown`) pinned at `b6225a1` as submodule `pokemon-showdown` |
| Format | Custom format "[Gen 9] VGC 2025 Reg I No Tera" = Reg I ruleset + `Terastal Clause` (server-enforced, both sides), in `showdown-custom-formats.ts`, copied into `pokemon-showdown/config/custom-formats.ts` |
| Opponent | Look for a doubles bot stronger than poke-env's `SimpleHeuristicsPlayer` but not far stronger (see below). Run H1 with it; tune the environments later if H1 fails |
| Time | No cuts planned up front; the full spec is implemented |

## Known facts that shape the design (details in `NOTES.md`)

1. VGC-Bench observation: 12 chunks (6 ours, 6 theirs) × 578 floats; embedding ids for ability, item and
   4 moves sit at fixed offsets. PPO network: `AttentionExtractor` (d_model 256, 3 layers, 4 heads,
   embed 32), separate actor/critic extractors, linear heads, slot-2 mask updated from slot-1 action.
2. The extractor's `pokemon_proj` is sized from the constant `chunk_obs_len`. Our per-Pokémon and field
   additions are appended to the end of every chunk, so a shared subclass in `src/vgc/net.py` (used by
   every arm) only resizes `pokemon_proj`.
3. Perish counters are effectively invisible in VGC-Bench's encoding (`PERISHk` effects stored with
   value 0, encoded as `min(v,8)/8`), and older counters may linger: our encoder takes the lowest k present.
4. Midsem poke-env traps still apply: `calc_reward` runs for both sides with one `battle_tag` (reward is
   computed in a wrapper from our side), ties return `truncated`, wait requests reach the agent,
   actions must be numpy ints, team preview is random unless overridden, usernames ≤ 18 chars and
   unique per launch.
5. Replay memory: ~7.1k floats per observation. Observations are stored once (next state by index) in
   float16; capacity may have to be below `TOTAL_STEPS` (decided after measuring).
6. `SimpleHeuristicsPlayer` never uses status moves and never switches to escape a perish count, so most
   Env B counters are inert against it. This motivates the opponent search.

## Layout

```
pokemon-showdown/            submodule (fork, b6225a1) + our custom format
third_party/vgc-bench/       submodule (bb493b6)
showdown-custom-formats.ts   our format, copied into the server config
requirements.txt             pinned, identical on all laptops
src/vgc/
  config.py                  every constant
  vgcbench.py                imports VGC-Bench modules (handles its cwd-relative data files)
  teamsheet.py               parse team files, species-keyed lookups
  teams.py                   fixed team for us; random (train) / stratified (eval) opponent teambuilders
  encoder.py                 VGC-Bench observation + perish/trap/protect/slot/field additions
  net.py                     shared extractor + PPO policy subclass
  reward.py                  baseline and perish-aware potentials, shaping bookkeeping
  env.py                     make_env(...): wrapper with masks, fallback, wait skipping, reward, info
  opponents.py               opponent players (heuristic, the stronger bot)
  pilots.py                  AttackPilot / PerishPilot (shared attack_choice), epsilon demo mode
  style_metrics.py           stub with the spec's definitions unless Aarush's lands first
  evaluate.py, recorder.py, callbacks.py, metrics.py, plotting.py   ported from midsem
  bench_env.py               throughput benchmark
  h1.py                      H1 runs, results/h1.csv, figures/h1.png
  ddqn/                      model, replay (uniform + PER sum-tree), agent, train_ddqn.py
tests/                       pure tests + live tests (skip without server)
docs/USAGE.md, NOTES.md
```

## Order of work

1. **Setup:** venv (3.13), submodules, `npm i` + build Showdown, custom format, `validate.js` on all teams,
   pinned `requirements.txt`.
2. **Probe battle** with logging to answer the open VERIFY items (context §4.2): team preview order,
   OTS contents, `battle.team`/`opponent_team` order, perish counters in poke-env and in the log, trap
   flags, best-of-1. Record in `NOTES.md`.
3. **Opponent search:** survey available doubles bots; integrate the candidate; measure it against
   `SimpleHeuristicsPlayer` (both piloting the same teams) to confirm "better, not much better".
4. **Gate 1 modules:** config, teamsheet, teams, encoder, net, reward, env, evaluate + recorder,
   `USAGE.md`; tests 2–5, 9; throughput benchmark → `TOTAL_STEPS`.
5. **Pilots** + test 6; **H1** smoke (100 battles per env) then full H1 with the chosen opponent.
6. **DDQN:** branching dueling network on the shared extractor, n-step masked double-Q targets, uniform
   replay, PER sum-tree, perish tagging; tests 7; sanity check (8.3); runs.
