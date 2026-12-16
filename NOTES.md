# Implementation notes (context.md Section 4.2 VERIFY items and other findings)

Checked on 2026-12-15 against: Python 3.13.15, poke-env fork `cameronangliss/poke-env@379a046`,
VGC-Bench `bb493b6`, Showdown fork `cameronangliss/pokemon-showdown@b6225a1`, stable-baselines3 /
sb3-contrib 2.8.0, torch 2.12.0, gymnasium 1.2.3. Paths: `venv/lib/python3.13/site-packages/poke_env/`.

## Versions and format

* **VGC-Bench HEAD cannot run our teams.** Since 2026-06-21 (`41f15e2`) it supports only Pokémon
  Champions formats (`gen9championsvgc2026regma/mb`). `bb493b6` (2026-06-20) is the last commit with
  Reg A–J. Its poke-env dependency is the `vgc-bench` branch of the fork, whose last commit is `379a046`
  (2026-06-07); it is pinned by commit in `requirements.txt`.
* **Format:** `gen9vgc2025reginotera` = `[Gen 9] VGC 2025 Reg I` + `Terastal Clause`
  (`showdown-custom-formats.ts`). Rule table: team preview, picked team size 4, adjust level 50, VGC
  timer, open team sheets, limit two restricted, Terastal Clause. `bestOfDefault` is false (single
  games). All 21 team files validate in Reg G, Reg I and this format (`validate.js`).
* VGC-Bench's vocabularies at `bb493b6` contain every ability, item and move of our 21 files (its
  encoder raises on unknown ids). Its `utils.py` reads `data/*.json` relative to the working directory:
  `vgc/vgcbench.py` imports it with the submodule as cwd.

## VERIFY answers

1. **Format / teams:** see above. 4-Pokémon teams load; `battle.team` is in file order.
2. **Action space:** `MultiDiscrete([107, 107])`. Per slot: 0 pass, 1–6 switch to
   `list(battle.team.values())[i-1]`, `7 + 5m + (t + 2)` move m (order of `active.moves`, = file order)
   at Showdown target t ∈ {−2..2} (1, 2 = `opponent_active_pokemon[0/1]`, −1, −2 = our slots, 0 = none or
   spread), 27–106 mega/z/dynamax/tera. `DoublesEnv.get_action_mask(battle)` returns both slots' masks
   concatenated (214). Ally targets are legal for some moves (e.g. Psychic on our partner = index 7).
   Per-slot masks cannot express joint constraints → `actions.resolve_joint` (counted).
3. **Single-agent wrapper:** `SingleAgentWrapper(DoublesEnv, opponent_player)`; reset/step return
   `{"observation", "action_mask"}` dicts. The opponent is only asked for `choose_move`
   (`start_listening=False`); the env's own `agent2` plays on the server.
4. **Live battle:** `wrapper.env.battle1` (ours), `.battle2` (opponent). Both share one `battle_tag`.
5. **Reward hook:** `calc_reward` is called once per `PokeEnv.step` for **both** battles, never on reset
   → the shaped reward is computed in `PerishEnv` from `battle1` only, once per agent step.
6. **Opponents:** poke-env `RandomPlayer`, `MaxBasePowerPlayer`, `SimpleHeuristicsPlayer`; VGC-Bench
   trained policies from HuggingFace `cameronangliss/vgc-bench-models` (see "Opponents" below).
7. **Perish counters / trapping / team sheets:** Showdown sends `|-start|<ident>|perish3|[silent]` right
   after `|move|<ident>|Perish Song|`, then `|-start|<ident>|perishK` at each end of turn and
   `|faint|<ident>` right after `perish0`. poke-env adds a separate `Effect.PERISH3/2/1/0` each time and
   **never removes the older ones** while the Pokémon stays in (e.g. PERISH3, PERISH2, PERISH1 together),
   so the count is the lowest k present (`mechanics.perish_count`). Switching out clears them. VGC-Bench's
   effect features encode `min(value, 8) / 8` and perish effects have value 0, so **perish counters are
   invisible in VGC-Bench's observation**; our encoder adds them. `battle.trapped[pos]` covers our own
   slots only; opponent trapping is computed by `mechanics.is_trapped` (context.md 7.2). With
   `accept_open_team_sheet=True`, `battle.opponent_team` holds all 4 opponent sets (species, ability,
   item, moves) at reset; Pokémon not yet on the field have `max_hp == 0` (treated as full HP, alive).
   The full protocol is in `battle._replay_data`.
8. **Team preview:** with `choose_on_teampreview=False` poke-env picks randomly; `teams.fixed_teampreview`
   replaces `teampreview` on both env players (and on every standalone player) to send `/team 1234` and
   mark all 4 selected (VGC-Bench's embedding asserts the selection flag).
9. **Tera:** banned by the format for both sides; the env asserts no gimmick index is ever legal.

## Other poke-env behaviour the env works around (as in the midsem)

* **Wait requests reach the agent** (only the opponent must act): the env steps through them with
  `[0, 0]` while `agent1_to_move` is False (0–2 per battle seen).
* **Ties come back as `truncated`** from `calc_term_trunc`; the env uses `terminated = battle.finished`
  and `truncated` only for the 300-step cap.
* **Actions must be numpy int64 arrays** (`action_to_order` calls `.item()`).
* **Usernames ≤ 18 characters** and new per process launch (`config.LAUNCH_TAG`): Showdown re-attaches
  an orphaned battle to the next login with the same name. `ShapedReward.reset` raises if Φ(s₀) ≠ 0.
* A perish request ordering detail: a forced-switch request after a faint arrives *after* that turn's
  end-of-turn perish tick but with the same `battle.turn`, so counts change once per turn, not once per
  request.

## Network (invariant 10)

VGC-Bench's PPO (`train.py`): SB3 `PPO` with `MaskedActorCriticPolicy`, `d_model=256`
(`AttentionExtractor`: 3 Transformer layers, 4 heads, 32-dim embeddings), separate actor/critic
extractors, linear heads. Its token projection is sized from the constant chunk length, so
`net.PerishAttentionExtractor` resizes it for our 591-float chunks. Two fixes in `net.PerishPolicy`:
VGC-Bench's `predict()` path (`get_distribution`) ignores the mask (VGC-Bench only calls `forward`), and an
all-illegal slot 2 after the slot-1 restriction gives NaN logits (fallback to slot 2's own mask).

## Opponents

* VGC-Bench checkpoints at HF revision `c15e5bc11e85` (2026-05-29): BC (`saves_bc/seed1/100.zip`) and
  BC-initialised self-play (`saves_bc_sp/reg_all/seed1/<k·983040>.zip`). Their weight shapes match our
  pinned stack exactly (token projection 764 = 578 + 6·31; vocabularies 320/586/955). Later checkpoints
  (2026-06-21) are Champions-era. Loaded as weights only (`torch.load(weights_only=True)`); never
  `PPO.load` on downloaded files. They sample (not argmax) with a private seeded torch RNG state.
* **Decision (2026-12-15): default opponent `bc`** (`config.OPPONENT`).
* `SimpleHeuristicsPlayer` in doubles never picks status moves (Taunt, Encore, Parting Shot, Protect) and
  never switches out to escape a perish count, so most Env B "counters" are inert against it.
* **Hang (fixed):** a second player with a username already logged in from the same process gets
  `|nametaken|`, its login fails (`Expected <name> to be logged in`) and its challenges are never
  accepted, so `battle_against` waits forever at ~0% CPU. The ladder built a new reference player per
  candidate with the same name. `config.account_name` now never hands out a name twice in a process
  (it redraws the 4-hex tag), which covers every script and `make_env`.
* **Ladder** (`results/opponent_ladder.csv`): head-to-head vs `SimpleHeuristicsPlayer`, both on random
  teams from the 20 environment teams, 300 battles each, Wilson 95%:

  | candidate | win rate vs heuristic |
  |---|---|
  | random | 0.077 [0.052, 0.112] |
  | maxbp | 0.377 [0.324, 0.433] |
  | bc | 0.507 [0.450, 0.563] |
  | bcsp1 | 0.530 [0.474, 0.586] |
  | bcsp5 | 0.610 [0.554, 0.663] |
  | bcsp20 | 0.647 [0.591, 0.699] |
  | bcsp50 | 0.700 [0.646, 0.749] |
  | bcsp100 | 0.707 [0.653, 0.755] |

  BC is level with the heuristic head-to-head in our 4-Pokémon, no-Tera setting, but plays differently
  (uses Protect and status moves, switches); the self-play checkpoints give a strength dial above it.

## Pilots

* "Incineroar uses Fake Out on turn 1" is applied on Incineroar's first turn on the field
  (`Pokemon.first_turn`): Incineroar never leads, and Fake Out only works on a Pokémon's first turn.
* As specified, the Perish pilot returns to SETUP whenever Gothitelle and Gengar are both active with no
  counters, even when no bench Pokémon is left to escape to (then our own Gothitelle dies to the count).
  `tests/test_pilots_live.py` checks from the logs that our Pokémon only faint from the count when no
  bench Pokémon was available at the start of that turn.

## H1 (2026-12-15, opponent `bc`, 100 battles per team, all 10 teams per environment)

| | Perish pilot | Attack pilot | |
|---|---|---|---|
| Env A | 0.311 [0.283, 0.340] | 0.189 [0.166, 0.214] | holds |
| Env B | 0.318 [0.290, 0.348] | 0.410 [0.380, 0.441] | holds |

Perish sequence completion 0.79 (A) vs 0.54 (B); Perish pilot loses Gothitelle or Gengar before the
song lands in 10% of B battles (< 1% in A). Per-team results vary widely (`results/h1_bc.csv`); held-out
A10 favours the attack pilot and held-out B09 the Perish pilot.

## Throughput (dev laptop, 12 cores, local server)

* Random legal actions, one env: ≈ 98 steps/s; three processes in parallel: 80–86 steps/s each.
* One 90-battle evaluation with the Transformer policy (untrained): ≈ 12 s on CPU (73 steps/s); GPU is
  slower for single observations (48 steps/s).

## DDQN (2026-12-15)

* **Sanity run** (`runs/ddqn_A_baseline_s0_sanity`, uniform, baseline reward, 50k steps, Env A): training win
  rate 0.2% → 4.3% (138 wins / 4,996 battles), 70% of wins with ≥ 1 perish knock-out (Perish Song in 71% of
  wins vs 30% of losses), wins mostly vs `bc`/`bcsp20` and team A02; Q calibrated (start Q −0.77 vs realised
  −0.83). Held-out evaluation flat (0.8–6.7%), and vs `random` 0.86 → 0.55, vs `maxbp` 0.31 → 0.12
  (`sanity_eval.csv`): context 8.3's check **fails**. Not yet resolved whether this is the pool's difficulty or a
  defect; next: a run trained and evaluated against `maxbp`.
* **Reward:** DDQN now uses `reward="perish"` (`config.DDQN_REWARD`); context.md 8.4 amended.
* **Speed:** see docs/DDQN_PLAN.md decision 8 (≈ 37–38 steps/s single, ≈ 46 steps/s total for two in parallel).
  A profile of one update (batch 128, RTX 3050): matrix multiplies ≈ 7 ms, attention fwd+bwd ≈ 4 ms,
  host→device copies ≈ 3 ms (pageable), elementwise ≈ 2 ms; ≈ 21.5 ms total GPU time.
* **/tmp is RAM-backed (tmpfs, 7.5 GB):** Claude Code's scratch files there (a from-scratch copy of the repo
  with its own venv) held ≈ 7 GB of RAM; deleting them raised MemAvailable from ≈ 2–4 GB to ≈ 9.6 GB.
