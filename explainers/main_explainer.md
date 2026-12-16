# What we are building, how, and why: a tutor's walk-through

This explainer assumes you know only the one-line idea of reinforcement learning (RL): *an agent tries
actions, gets rewards, and gradually learns which actions lead to more reward.* Everything else is built
up from there, with everyday examples, and always tied back to this project. Double DQN gets the most
space, because it is the algorithm Kabir implements.

Contents:

1. The goal of the project
2. The game, just enough of it
3. The Perish Trap, and why it is hard to learn
4. The experiment: two worlds, four learners
5. H1: does Perish Trap actually pay off where we think it does? (scripted pilots)
6. A short RL vocabulary (needed for everything after this)
7. H6: can we hint at the strategy without cheating? (reward shaping, PPO)
8. H2: does remembering rare successes help? (Double DQN and prioritised replay), the long section
9. How we measure, and why we are careful
10. Where things stand

---

## 1. The goal of the project

**One sentence:** *Which RL methods can learn a strategy whose payoff arrives several moves after the key
decision, and only if a whole sequence is completed, and can they also learn to drop it when it stops
working?*

A real-life version of this question: imagine teaching someone to cook a soufflé. You whisk, fold, bake,
and only 30 minutes later do you find out whether it rose. If it collapsed, which step was wrong? The
folding? The oven? A learner who only gets "good" or "bad" at the very end has a hard time working out
which early choice deserved the credit or the blame. On top of that, a soufflé only works if *every* step
is done right; doing three of four steps gives you nothing. This is called the **credit assignment
problem**, and it is one of the central difficulties in RL.

We study it in a game where we can control exactly how delayed and how fragile the payoff is: Pokémon
doubles battles, with a specific strategy called **Perish Trap**.

The second half of the question matters just as much. A good learner should not become attached to a
clever trick: if the opponents can counter it, it should switch to something else. A chess player who
loves a particular opening must still abandon it against an opponent who has prepared the refutation.

## 2. The game, just enough of it

* Two players. Each brings **4 Pokémon** (creatures). Two of each side's are on the field at once
  ("doubles"), the other two wait on the bench.
* Every turn, each player gives **one order to each of their two active Pokémon**: use one of its 4 moves
  (an attack, a shield, a status effect...) on some target, or swap it with a benched Pokémon.
* Both players choose at the same time, without seeing each other's choice; then the turn resolves.
* A Pokémon whose health reaches zero **faints**. You lose when all four of yours have fainted.

We use the competitive format **VGC** (Video Game Championships), regulation I, on **Pokémon Showdown**, an
open-source battle simulator that runs locally on the laptop. We switch off one gimmick, Terastallization,
for both sides, to keep the game smaller. Both sides see each other's full team sheet from the start
("open team sheets"), as in real tournaments.

For the learner, one **step** = one decision request for both active Pokémon. A battle is typically 9 to
11 such steps long.

## 3. The Perish Trap, and why it is hard to learn

Our team is: Gothitelle, Gengar, Incineroar, Amoonguss. The first two are the heart of the trap.

* **Gothitelle** has the ability **Shadow Tag**: while it is on the field, opposing Pokémon *cannot switch
  out*. Think of it as locking the doors of a room.
* **Gengar** knows **Perish Song**: every Pokémon on the field (ours included!) gets a countdown that
  goes 3, 2, 1, 0 over the next turns, and faints at 0 unless it leaves the field first. Think of it as
  starting a fire alarm timer in the room.

The combination: lock the doors (Shadow Tag), start the timer (Perish Song), survive a few turns (use
**Protect**, a move that blocks attacks for one turn), and at count 1 **walk our own Pokémon out** (we can
leave: the lock only affects the opponent). When the timer hits 0, the opponents who are still locked in
faint. Two knock-outs, without needing to out-damage anything.

Why this is a hard learning problem, mapped to the soufflé:

| Difficulty | In Perish Trap | Everyday version |
|---|---|---|
| **Delayed payoff** | The key move (Perish Song) is rewarded 3–4 turns later | Studying weeks before an exam |
| **All-or-nothing sequence** | Sing, but forget to switch out at count 1, and *your own* Pokémon faint too | A recipe that fails if any step is skipped |
| **Looks bad at first** | Perish Song does no damage; Protect does nothing visible | Paying into a pension: money leaves now, value appears decades later |
| **Rare by chance** | A learner pressing random buttons almost never completes the full sequence | Monkeys typing Shakespeare |

So an RL agent has to (a) *stumble on* the full sequence by chance at least a few times (**exploration**),
and (b) correctly *give credit* to the early Perish Song for the knock-outs that happen several steps
later (**credit assignment**).

## 4. The experiment: two worlds, four learners

### Two worlds (environments)

The same team of ours fights two different pools of opponents:

| World | Opponent teams | What a smart agent should do |
|---|---|---|
| **Env A: Perish favoured** | No counters to the trap | Learn Perish Trap and keep it |
| **Env B: Perish countered** | Every team has ≥ 2 counters: Ghost types (immune to Shadow Tag), "pivot" moves that switch out anyway (U-turn, Volt Switch), Sucker Punch, Taunt/Encore, the ability Soundproof (immune to Perish Song) | Drop Perish Trap and just attack |

Each world has **10 opponent teams**. Teams 01–07 are used for training; 08–10 are **held out** and only
used to evaluate, the same way a teacher keeps some exam questions the students have never seen.

### The opponent players

Someone has to pilot the opposing teams. We use trained agents from **VGC-Bench** (a published benchmark,
Angliss et al., AAMAS 2026):

* `bc`: an agent trained to imitate human players ("behaviour cloning", Section 7.3);
* `bcsp20`, `bcsp100`: the same agent after 20M and 100M steps of self-play training.

Each training battle draws one of these three at random. A fourth, `bcsp70`, is **never** trained
against and only appears in evaluation: a held-out *opponent*, like the held-out teams. Against the
simple built-in poke-env bot, they win 51%, 65%, 71% (and `bcsp70` 71%) of the time: stronger than the
simple bot, but not unbeatable.

### Four learners ("arms"), one per teammate lever

| Arm | Algorithm | What is different | Owner |
|---|---|---|---|
| PPO baseline | PPO | nothing: the plain learner | Aarush |
| PPO + perish-aware potential | PPO | a better "hint" in the reward (H6) | Aarush |
| BC → PPO | imitation, then PPO | starts from watching a scripted Perish player | Adriana |
| **Double DQN (+ PER)** | Double DQN | **remembers and re-studies old experiences** (H2), with the perish-aware hint | **Kabir** |

The comparison is only fair if *everything else* is identical: same game, same observations, same reward
(except where the arm's lever is the reward), same network size, same number of steps (200,000), same
opponents, same evaluation. That is why everyone imports the same shared code instead of copying it.

## 5. H1: does Perish Trap actually pay off where we think it does?

**The hypothesis.** In Env A, a scripted Perish player wins clearly more than a scripted attacker; in Env B
the reverse.

**Why this comes first.** It is a *precondition*. If Perish Trap did not actually win more in Env A, then
"the RL agent didn't learn Perish Trap" would tell us nothing: there would be nothing worth learning.
Before testing whether students can discover a shortcut, check that the shortcut exists.

**How: two hand-written players ("pilots"),** identical except for the Perish line, so the comparison is
strategy against strategy, not good code against bad code:

* **Attack pilot:** every turn, each Pokémon picks the attack with the best expected damage
  (power × same-type bonus × type effectiveness × accuracy). It never protects and never switches unless
  forced.
* **Perish pilot:** a little state machine:
  1. **SETUP**: Gengar sings Perish Song; Gothitelle protects.
  2. **STALL**: while the opponents' counters are 3 or 2, protect (no two turns in a row: Protect then
     fails), otherwise attack. Gothitelle never leaves (that would unlock the doors).
  3. **ESCAPE**: at count 1, switch our counted Pokémon out to the bench.
  4. **CLEANUP**: attack with what is left.
  5. If Gothitelle or Gengar faint before the song lands: give up the plan and play the attack pilot.

Nothing here learns; it is the same plan every time, like a cooking robot following a recipe exactly.

**What we found** (1,000 battles per cell against each pool agent, 3,000 pooled; Wilson 95% intervals):

| | Perish pilot | Attack pilot | |
|---|---|---|---|
| Env A, pooled | **0.210** [0.195, 0.225] | 0.121 [0.109, 0.133] | Perish wins more ✓ |
| Env B, pooled | 0.197 [0.183, 0.212] | **0.279** [0.263, 0.295] | Attack wins more ✓ |

H1 holds against every pool agent separately as well. In Env A, 79% of songs complete the sequence; in
Env B only 52%, because the counters work. Both pilots win rarely in absolute terms: these opponents are
good, which leaves room for the learners to do better.

## 6. A short RL vocabulary

Everything after this uses these words, so here they are once, with our project's version of each.

* **State (s)**, what the agent sees. Here: a list of **7,092 numbers** describing all 8 Pokémon (health,
  moves, items, status, ...), the field, plus our additions: each Pokémon's **perish counter**, whether it
  is **trapped**, whether it **protected last turn**, and which slot it is in. (The benchmark's own
  description could not show the perish counter at all, so without our additions the agent would be
  blind to its own timer.)
* **Action (a)**, what the agent does. For each of the 2 slots: one of **107** choices (pass, switch to
  one of 6, or move m at target t). Most are illegal at any moment (you cannot use a move you don't have,
  or switch to a fainted Pokémon), so every request comes with a **mask**: a yes/no list of which actions
  are legal. Our learners never pick an illegal action.
* **Reward (r)**: +1 for winning, −1 for losing, at the end of the battle; small "hint" rewards in
  between (Section 7).
* **Policy (π)**: the agent's rule for choosing actions in a state. Learning = improving the policy.
* **Return**: the total reward from now on, with future rewards counted a little less: a reward k steps
  away is multiplied by γ^k. We use **γ = 0.99**, so a win 10 steps away still counts 0.99^10 ≈ 0.90.
  (Like money: a pound next year is worth slightly less than a pound today.)
* **Value**: how good a situation is, i.e. the return you expect from here. Two kinds:
  * V(s): how good the *position* is, if you keep playing your usual way;
  * **Q(s, a)**: how good it is to take *this action* now and then play your usual way. If you know Q,
    choosing is easy: pick the action with the highest Q.
* **On-policy vs off-policy**: an on-policy learner (PPO) only learns from what its *current* self just
  did, then throws the data away. An off-policy learner (DQN) can learn from *any* past experience, even
  from when it played differently. This difference is the heart of H2.

## 7. H6: can we hint at the strategy without cheating? (reward shaping, PPO)

### 7.1 The problem with only +1/−1

If the only feedback is win/lose at the end, the learner is like a student who only ever sees their final
grade, never the marked homework. Learning is slow. So we add **shaping**: small rewards during the battle
that say "that turn went well/badly".

### 7.2 The danger: rewarding the wrong thing

Shaping is risky. A famous kind of failure: reward a cleaning robot for "not seeing dirt", and it learns
to close its eyes. If we rewarded "dealing damage", an agent might learn to deal damage instead of
winning. Worse for us: if we rewarded "using Perish Song", we would be *telling* the DQN and PPO agents
what to do, and the whole experiment (can they *discover* it?) would be ruined.

### 7.3 The safe way: potential-based shaping

There is one known safe recipe (Ng, Harada & Russell, 1999). Define a **potential** Φ(s): a score for "how
good does the board look". Then give, at every step,

```
shaped reward = r + γ·Φ(next state) − Φ(current state)
```

The hint is *the improvement in the score*. Why this is safe: over a whole battle these differences
**cancel out** (telescope), like the change in your bank balance over a year equals the sum of the daily
changes, whatever happened in between. We also set Φ = 0 at the start and at the very end, so the total
hint over a battle is exactly zero. The shaping can move credit *earlier in time* (the learner hears "good
turn!" immediately instead of 8 turns later), but it **cannot change which strategy is best**. We test
this on every single battle: the discounted sum of the hints must be 0 to within 10⁻⁶.

Our two potentials (N = 4 Pokémon per side):

* **Baseline:** Φ = ½·(our total health − their total health)/4 + ½·(our alive count − their alive count)/4.
  "Being ahead in health and numbers is good."
* **Perish-aware:** the same, but an opponent with perish count k *who is trapped* counts as only k/4
  alive (3/4, then 2/4, then 1/4). In plain words: *a trapped Pokémon on a countdown is already partly
  gone*. When Perish Song lands on two trapped opponents, the board score jumps immediately, so the
  learner gets credit right after singing instead of three turns later.

This still never rewards Perish Song itself: the score only reflects what the countdown *will* do to
trapped opponents, and the telescoping guarantee means it cannot make Perish Trap more attractive than
it really is. In Env B, where opponents escape or are immune, the score does not jump (they are not
trapped, or have no counter), so it should not lure the agent into a losing strategy.

**H6 (run by Aarush, reward implemented by Kabir):** the perish-aware potential closes most of the gap
between plain PPO and the other arms in Env A, without increasing Perish use in Env B.

**The Double DQN arm also uses the perish-aware potential** (a change from the original plan, made on
15 Dec). A first 50,000-step DDQN run with the baseline potential started winning, mostly through Perish
Trap, but only on a few teams and against the weaker opponents. The perish-aware hint tells it about a
successful song three turns earlier. A consequence for the comparison: DDQN should now be compared with the
"PPO + perish-aware potential" arm, so that the only difference is the learning rule (replay vs no replay),
not the reward.

### 7.4 PPO in one paragraph

PPO (Proximal Policy Optimisation) is the most common modern RL algorithm. It plays a batch of games
with its current policy, estimates for each decision whether it turned out better or worse than expected
(the **advantage**), and nudges the policy to make the better-than-expected actions more likely. The
"proximal" part: each nudge is clipped to stay small, like a driving instructor who lets you adjust the
steering a little at a time, not yank the wheel. Then the batch is **thrown away** and new games are
played. This makes PPO stable, but it means a rare success, say the one battle in 500 where the full
Perish sequence happened by luck, is learned from once and then forgotten.

**Behaviour cloning (BC → PPO, Adriana's arm)** first trains the network to *imitate* a demonstrator (our
Perish pilot with some random noise added, so it is not perfect), like an apprentice watching a master,
then continues with PPO. Its lever: the agent starts having *seen* the sequence many times.

## 8. H2: does remembering rare successes help? (Double DQN), the long section

**H2:** an agent with a **replay memory** (Double DQN) discovers Perish Trap in Env A more often or earlier
than PPO; **prioritised replay (PER)** helps further.

To understand why this is plausible, and how the algorithm works, we build it up in layers. Each layer
fixes a problem with the previous one.

### 8.1 Layer 1: Q-learning, learning by "what did I expect vs what happened"

Q-learning keeps an estimate Q(s, a) for every situation and action. After each step it compares:

* what it *expected*: Q(s, a);
* what it *now believes*: the reward it just got plus the value of the best next action,
  r + γ · max over a′ of Q(s′, a′).

The difference is the **TD error** ("temporal difference": the surprise). Q(s, a) is moved a little
toward the new belief.

Everyday version: a commuter estimates "the 8:05 train gets me in by 9:00". One day it arrives at 9:20.
They don't throw away their estimate; they shift it a little later. Next time they also learn that "being
on the 8:05 when it's raining" is worse. Over many days the estimates become accurate. Crucially, the
commuter updates the estimate for the *train choice* using how good the *next* situation is ("I'm now at
the station at 9:20"), not waiting until the end of the day. This **bootstrapping** (updating a guess
with another guess) is what lets credit flow backwards step by step: once "two trapped opponents at
count 1" is known to be good, "just sang Perish Song" learns to be good, because it leads there.

### 8.2 Layer 2: DQN, a neural network instead of a table

Our state is 7,092 numbers: no table could list every situation. So Q is a **neural network**: input the
state, output a Q-value for every action. "Deep Q-Network" (DQN, Mnih et al. 2015, the system that learned
Atari games from pixels). We use the *same* network body as the PPO arms: VGC-Bench's Transformer, which
reads the 12 Pokémon as 12 "tokens" and lets each attend to the others (like each player at a card table
looking at everyone else's hand). Same body for every arm, so differences come from the learning rule,
not from network size.

Training a neural network on the "expected vs happened" rule naively is unstable, for two reasons that the
next two layers fix.

### 8.3 Layer 3: the replay memory, the key idea for H2

**Problem.** Consecutive steps of one battle are extremely similar. Learning from them in order is like
studying for an exam by reading one chapter fifty times in a row: you over-fit to that chapter and forget
the rest. Also, each experience would be used once and lost.

**Fix: experience replay.** Every step is written into a large memory as a record
(state, action, reward, next state). Each training update draws a random **batch of 128** records from the
whole memory. Experiences are shuffled (no more fifty-times-the-same-chapter) and **every experience can
be re-studied many times**.

Everyday version: a diary of every match you have played, and before each new match you re-read 128
random pages. A brilliant move from three weeks ago still gets re-read.

**Why this is the H2 lever.** Suppose the full Perish sequence happens by luck in one battle out of 500.
PPO learns from it once, then discards it. DQN keeps those few winning steps in memory and keeps sampling
them, again and again, until their value has propagated back to "sing Perish Song". Rare successes get
*remembered*. Our memory holds every step of the run (200,000 records); nothing is ever overwritten.

### 8.4 Layer 4: the target network, stop chasing a moving goal

**Problem.** The learning rule moves Q(s, a) toward r + γ·max Q(s′, a′), but that target is computed with
the *same* network that is being changed. Every update shifts the target too. It is like trying to hit a
dartboard that moves whenever you throw.

**Fix:** keep a second, slowly-changing copy of the network, the **target network**, and compute targets
with it. We update it softly: after each learning step, the target copy moves 0.5% of the way toward the
learning network (τ = 0.005). The goal still moves, but slowly enough to aim at.

### 8.5 Layer 5: Double DQN, curing optimism

**Problem: the max makes you over-optimistic.** The target uses "the best next action". But Q-values are
noisy estimates, and the *maximum* of several noisy estimates is biased upwards.

Everyday version: you are choosing a restaurant from ten, each with three online reviews. The one with the
highest average is probably good, but it is also probably the one that got *luckily* generous reviews. Its
true quality is likely lower than its score. If you always trust the highest score, you are systematically
disappointed. DQN does exactly this at every step, and the optimism compounds as values are copied
backwards, so the agent can grow very confident about moves that are only lucky.

**Fix (van Hasselt, Guez & Silver, 2016): separate choosing from scoring.**

* the **learning (online) network chooses** which next action looks best;
* the **target network scores** that chosen action.

Two different "judges" make independent mistakes, so one network's lucky overestimate is not
automatically confirmed by the same network. Restaurant version: pick the restaurant by its reviews, but
judge how good it is by asking a friend who ate there. That is the whole of Double DQN; it is a one-line
change, and it substantially reduces over-optimism.

We log a check of this every battle: the Q-value predicted at the battle's first decision against the
return actually obtained. A large persistent gap means over-optimism.

### 8.6 Layer 6: n-step returns, look a few moves ahead before guessing

Plain Q-learning looks one step ahead, then trusts a guess. Credit then crawls backwards one step per
update. With a payoff 3–4 turns after Perish Song, that is slow.

We use **3-step returns**: the target is the actual rewards of the next 3 steps plus a guess only after
that:

```
target = r_t + γ·r_{t+1} + γ²·r_{t+2} + γ³ · (value at step t+3)
```

Real rewards travel three steps back in one update instead of one. Like checking the weather for the next
three days from the forecast you can see, and only guessing beyond that. If the battle ends within those 3
steps, we just use the real rewards and no guess (after the end there is nothing to guess).

### 8.7 Layer 7: dueling heads, "how good is the position" vs "how good is this move"

In many positions, the choice barely matters (you're winning comfortably, or losing hopelessly). The
**dueling** design (Wang et al., 2016) splits the network's output into:

* **V(s)**: how good the position is, whatever you do;
* **A(s, a)**: how much better or worse each action is than average, the *advantage*.

and recombines them: Q(s, a) = V(s) + A(s, a) − (average A over the legal actions).

Everyday version: when a football team is 5–0 up, it hardly matters which pass you make; the score
already tells you the position is good. The network can learn "this position is good" from *every* action
taken in it, instead of learning it separately for each of hundreds of actions. We average only over
*legal* actions, so impossible moves never distort the values of real ones.

### 8.8 Layer 8: branching, two Pokémon, two decisions

Every turn we choose an action for *two* Pokémon. Treating each pair as one action would mean 107 × 107 ≈
11,000 joint actions per turn, far too many to learn values for. Instead (Tavakoli et al., 2018), the
network has **one shared body and one advantage head per slot**: Q₁ for the left Pokémon, Q₂ for the right.

Everyday version: a band with a guitarist and a drummer. You don't need to rate all ~11,000
guitar-chord-and-drum-beat combinations; you rate each musician's options, with both listening to the
same song (the shared body).

One snag: some *pairs* are illegal even when each half is legal (both Pokémon switching to the same
bench Pokémon). So the second slot chooses **after** the first, from the options still legal given the
first slot's choice: the same rule the PPO arms' policy uses. The learning target averages the two
heads' values.

### 8.9 Layer 9: exploration with ε-greedy

If the agent always picks its current best guess, it never tries anything new, and never stumbles on
Perish Trap. So with probability **ε** it picks a random *legal* action instead (separately for each
slot). ε starts at **1.0** (fully random: pure exploration) and falls linearly to **0.05** over the first
quarter of training, then stays there. Everyday version: a new city, where in the first week you try
random restaurants, later mostly go to your favourites with the occasional new one.

### 8.10 Putting it together: one training step

```
1. See the state and the mask of legal actions.
2. Q-network gives Q₁ and Q₂ for every action.  Slot 1: best legal (or random with prob ε).
   Slot 2: best still-legal given slot 1 (or random with prob ε).
3. Play the step on the Showdown simulator. Get the reward and the next state.
4. Write it into the replay memory (as part of a 3-step record).
5. Draw 128 random records from memory. For each:
     - online network picks the best next actions (slot 1, then slot 2 given slot 1);
     - target network scores them;  target = 3 real rewards + γ³ · that score (0 if the battle ended);
     - error = target − Q(state, action actually taken), for each slot; average the two.
6. Nudge the online network to reduce the errors (Adam optimiser, learning rate 1e-4, Huber loss, which
   treats very large errors gently so one weird battle can't yank the network). Move the target network
   0.5% toward the online one.
7. Every 10,000 steps: pause and evaluate (Section 9).
```

All of these settings are standard defaults written in `config.py` and are **not tuned**: tuning one arm
and not the others would make the comparison unfair.

### 8.11 Prioritised replay (PER): study your biggest mistakes

Uniform replay re-reads random diary pages. **Prioritised replay** (Schaul et al., 2016) re-reads the pages
where you were *most surprised*, those with the largest TD error, more often. Each record's chance of
being drawn is proportional to (|error| + tiny)^0.6. The 0.6 softens it: surprising records are favoured,
but boring ones still get read sometimes.

Everyday version: before an exam, you spend more time on the questions you got most wrong in practice
than on the ones you already know.

**A correction is needed.** Studying the surprising pages more often distorts the picture: you would think
surprises are more common than they are. So each sampled record's update is weighted down by an
**importance weight** that undoes the over-sampling. The correction starts partial (β = 0.4) and grows to
full (β = 1.0) by the end of training, when accuracy matters most. We normalise these weights by the
largest weight *in the batch*. An earlier version normalised by the largest in the whole memory, and one
near-zero-error record made every other weight about 100× smaller, which would have made the PER agent
learn far more slowly than the uniform one for a reason unrelated to prioritisation.

**The honest caveat in H2.** PER favours *surprise*, not *success*. In Pokémon a lot of surprise is just
dice: a 90%-accurate attack missing, a critical hit. Those records get prioritised too. So PER may spend
its extra attention on luck rather than on the rare Perish successes, and its benefit may be blunted. That
is a prediction worth testing, not a flaw in the experiment.

**How we will see the mechanism.** Every step is tagged "Perish-related" if Perish Song was chosen or any
Pokémon on the field has a counter. The tag never changes what is sampled; we only *count*. Every 1,000
steps we log the share of Perish-related records in the memory and in the batches actually studied.
Under uniform replay these two shares match (we check: about 13–18% in both). Under PER, if the batches
contain *more* Perish records than the memory, prioritisation is steering attention toward the trap; if
not, the surprise is going elsewhere.

### 8.12 Engineering choices you might wonder about

* **Memory size.** One state is 7,092 numbers. 200,000 steps of them in normal precision (4 bytes each) is
  5.7 GB, too much for a 14 GB laptop running other things. We store each state **once** (the 3-step
  records just point to it) and in **half precision** (2 bytes): 2.8 GB. We measured the rounding on real
  states: identifiers come back exactly, and the largest change in any value is 0.00024. Everything that
  computes (the network, its training) stays in full precision.
* **Speed.** One learning step takes about 20 ms of GPU work on this laptop, and a battle step about 11 ms
  of CPU and simulator time. Instead of doing them one after the other, the program starts the learning step
  on the GPU and plays the next battle step on the CPU *while the GPU is busy*, like putting the kettle on
  before you start making the toast. That took a run from about 25 to about 37 steps per second: roughly
  1.5 hours per 200,000-step run. Two runs side by side share the one GPU, so together they are only about
  20% faster than one.
* **Sanity check before any claim.** Before comparing Perish discovery, a 50,000-step DDQN run must
  clearly beat a random player and a "max damage" player. If it can't, the problem is a bug (masks,
  targets), not a finding.

## 9. How we measure, and why we are careful

* **Evaluation every 10,000 steps:** 120 battles with exploration switched off (the agent's real best
  play), on the 3 **held-out teams**, against the 3 training opponents and the held-out `bcsp70`, 10
  battles per team-opponent pair, in a fixed order. Fixed and balanced, so the curve moves because the
  agent changed, not because it happened to meet easier opponents.
* **Wilson 95% intervals** on every win rate. With 120 battles, a win rate of 0.30 really means "somewhere
  around 0.22–0.39". Differences inside that range are noise. The intervals keep us from over-reading
  small samples.
* **Style metrics,** because winning more is not the question; *how* it wins is:
  * **Perish use rate:** fraction of battles where our Gengar sang;
  * **Perish win share:** fraction of wins where at least one opponent fainted from the countdown;
  * **Sequence completion:** fraction of songs after which an opponent fell to the count and none of ours did;
  * **Discovery step:** the first evaluation from which Perish use stays ≥ 50% for two evaluations in a
    row ("never" if it doesn't happen).
* **Seeds.** Each arm runs several times with different random seeds (0, 1, 2). RL results vary a lot
  between seeds; one lucky run proves nothing. We show every seed, not just the average.
* **Fairness checks.** Every run records the exact code version (git commit), all settings and library
  versions. Changing code in the middle of a batch means restarting the whole batch.

## 10. Where things stand (15 Dec 2026)

* Shared environment, observation, rewards, evaluation and run recording: done and tested (49 automatic
  tests), shared with the group.
* H1: holds in both worlds, against every opponent agent and pooled (Section 5).
* Double DQN and Double DQN + PER: implemented and unit-tested (17 tests: legal actions in acting and in
  targets, 3-step returns at battle ends, Double-DQN targets by hand, prioritised sampling frequencies and
  weights, checkpoint round trip). Both passed short end-to-end runs.
* The first 50,000-step sanity run (baseline reward) learned to win a little in training, mostly through
  Perish Trap (70% of its wins), but did not yet improve on the held-out evaluation, and got worse against
  simple bots it never trains against. Changes since: the perish-aware reward for DDQN, a ~1.5× faster
  training loop.
* Next: a diagnostic run trained against a simple opponent (`maxbp`), to separate "the implementation is
  wrong" from "the opponent pool is very hard"; then the main runs.

### Further reading (the papers behind each layer)

* Q-learning and TD learning: Sutton & Barto, *Reinforcement Learning: An Introduction*, chapters 6–7 (free online).
* DQN, replay, target network: Mnih et al., "Human-level control through deep reinforcement learning", *Nature* 2015.
* Double DQN: van Hasselt, Guez & Silver, AAAI 2016.
* Dueling networks: Wang et al., ICML 2016.
* Prioritised replay: Schaul et al., ICLR 2016.
* Action branching: Tavakoli, Pardo & Kormushev, AAAI 2018.
* n-step returns and combining all of the above: Hessel et al., "Rainbow", AAAI 2018.
* Potential-based shaping: Ng, Harada & Russell, ICML 1999.
* PPO: Schulman et al., 2017.
* VGC-Bench: Angliss, Cui, Hu, Rahman & Stone, AAMAS 2026.
