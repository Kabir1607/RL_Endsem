"""The shared environment (context.md Section 4.3): poke-env DoublesEnv + SingleAgentWrapper against a fixed
opponent agent (or a pool of agents, one drawn per battle), wrapped so that

* one step = one decision request for both slots (wait requests are stepped through internally);
* observations are {"observation": float32 (encoder.OBS_LEN,), "action_mask": int8 (214,)}, the layout
  VGC-Bench's policy reads; action_masks() returns the same mask as bool for sb3-contrib;
* the action is MultiDiscrete([107, 107]); jointly illegal pairs are fixed by actions.resolve_joint and
  counted (info["fallback"], battle_end["fallback_count"]);
* gimmick (incl. Tera) indices are never legal (asserted; the format bans Tera for both sides);
* the reward is computed once per step for our side only (reward.ShapedReward);
* terminated = battle finished (ties included); truncated only at MAX_EPISODE_STEPS;
* at the end of a battle info["battle_end"] summarises it (train_episodes.csv fields + style).

See NOTES.md for the poke-env behaviour each piece works around.
"""

import numpy as np
from gymnasium import Wrapper
from gymnasium.spaces import Box, Dict, MultiDiscrete
from poke_env import AccountConfiguration
from poke_env.environment import DoublesEnv, SingleAgentWrapper

from vgc import actions, battle_logs, config, encoder, mechanics, teamsheet
from vgc.opponents import make_opponent
from vgc.reward import ShapedReward
from vgc.teams import (RandomOpponentTeambuilder, StratifiedOpponentTeambuilder, fixed_teampreview, parse_pool,
                       pool_label)

SPLITS = ("train", "eval", "all")
ROLE_ACCOUNTS = {"train": ("agent", "opp"), "eval": ("eval", "evopp")}
GIMMICKS = np.array(list(config.GIMMICK_ACTIONS))
MASK_SPACE = Box(0, 1, shape=(2 * config.ACT_LEN,), dtype=np.int8)
OBSERVATION_SPACE = Dict({"observation": encoder.OBSERVATION_SPACE, "action_mask": MASK_SPACE})
ACTION_SPACE = MultiDiscrete([config.ACT_LEN, config.ACT_LEN])
_ZERO_OBS = np.zeros(encoder.OBS_LEN, dtype=np.float32)


class PerishDoublesEnv(DoublesEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_spaces = {a: encoder.OBSERVATION_SPACE for a in self.possible_agents}

    def embed_battle(self, battle):
        if battle.player_username != self.agent1.username:
            return _ZERO_OBS  # the opponent side's embedding is never used
        return encoder.embed(battle)

    def calc_reward(self, battle):
        return 0.0  # computed once per step in PerishEnv (called here for both sides; NOTES.md)


class PerishEnv(Wrapper):
    """Gymnasium wrapper around SingleAgentWrapper(PerishDoublesEnv, opponent). See module docstring."""

    def __init__(self, env, reward_kind, opp_teams, players, max_steps=config.MAX_EPISODE_STEPS):
        super().__init__(env)
        self.observation_space = OBSERVATION_SPACE
        self.action_space = ACTION_SPACE
        self.reward_fn = ShapedReward(reward_kind)
        self.reward_kind = reward_kind
        self.opp_teams = opp_teams
        self.players = players  # opponent agent name -> Player (choose_move only)
        self.opp_name = None
        self._log_dir = None
        self._log_every = 1
        self._log_meta = {}
        self._ends = 0  # finished battles of this env
        self.max_steps = max_steps
        self._mask = None
        self.team_id = None

    # ---- access for policies, pilots and loggers ----

    @property
    def poke_env(self):
        return self.env.env

    @property
    def battle(self):
        return self.poke_env.battle1

    @property
    def opponent(self):
        return self.env.opponent

    @opponent.setter
    def opponent(self, player):
        self.env.opponent = player

    def action_masks(self):
        return self._mask.astype(bool)

    def _obs(self, raw, terminal):
        mask = np.asarray(raw["action_mask"], dtype=np.int8)
        if not terminal:
            m = mask.reshape(2, config.ACT_LEN)
            if not m.any(axis=1).all():
                raise RuntimeError(f"{self.battle.battle_tag}: a slot has no legal action")
            if m[:, GIMMICKS].any():
                raise RuntimeError(f"{self.battle.battle_tag}: gimmick index legal {np.flatnonzero(mask)}")
        self._mask = mask
        return {"observation": np.asarray(raw["observation"], dtype=np.float32), "action_mask": mask}

    def set_battle_log(self, directory, every=1, **meta):
        """Save the full log of every `every`-th finished battle to `directory` (battle_logs.save); meta (e.g.
        phase="eval", step=10000) goes into the directory's index.csv. directory=None switches logging off."""
        self._log_dir = None if directory is None else str(directory)
        self._log_every = max(1, int(every))
        self._log_meta = meta

    def _use_opponent(self, name):
        """Make `name` decide for the opponent side of the battle that reset() just started (the opponent
        is only asked for choose_move, so swapping it between battles is safe)."""
        player = self.players[name]
        if self.env.opponent is not player:
            self.env.opponent = player
            player.reset_battles()
            player._battles[self.poke_env.battle2.battle_tag] = self.poke_env.battle2

    # ---- gymnasium API ----

    def reset(self, *, seed=None, options=None):
        raw, info = self.env.reset(seed=seed, options=options)
        battle = self.battle
        self.team_id = self.opp_teams.sent[-1]
        self.opp_name = self.opp_teams.sent_opp[-1]
        self._use_opponent(self.opp_name)
        seen = teamsheet.identify_team(battle)
        if seen != self.team_id:
            raise RuntimeError(f"{battle.battle_tag}: teambuilder sent {self.team_id} but preview shows {seen}")
        self.reward_fn.reset(battle, self.team_id)
        self._steps = 0
        self._waits = 0
        self._fallbacks = 0
        return self._obs(raw, terminal=False), info

    def step(self, action):
        action = np.asarray(action, dtype=np.int64).reshape(2)
        pre_battle = self.battle
        perish_related = _perish_related(pre_battle, action)
        action, fired = actions.resolve_joint(action, self._mask)
        self._fallbacks += fired
        raw, _, _, _, info = self.env.step(action)
        while not self.battle.finished and not self.poke_env.agent1_to_move:
            raw, _, _, _, info = self.env.step(np.zeros(2, dtype=np.int64))  # ignored: only the opponent acts
            self._waits += 1
        battle = self.battle
        reward, r = self.reward_fn.step(battle)
        self._steps += 1
        terminated = battle.finished
        truncated = not terminated and self._steps >= self.max_steps
        obs = self._obs(raw, terminal=terminated)
        info = dict(info, fallback=fired, perish_related=perish_related, executed_action=action)
        if terminated or truncated:
            info["battle_end"] = dict(
                battle_tag=battle.battle_tag,
                opp_team=self.team_id,
                opponent=self.opp_name,
                outcome=int(r),
                truncated=truncated,
                len_steps=self._steps,
                len_turns=battle.turn,
                wait_skips=self._waits,
                fallback_count=self._fallbacks,
                disc_shaping_sum=self.reward_fn.disc_shaping,
                ep_return_shaped=self.reward_fn.shaped_return,
                max_abs_shaping=self.reward_fn.max_abs_shaping,
                **mechanics.battle_style(battle),
            )
            self._ends += 1
            if self._log_dir is not None and self._ends % self._log_every == 0:
                battle_logs.save(battle, self._log_dir, self._ends,
                                 meta={**info["battle_end"], **self._log_meta})
        return obs, reward, terminated, truncated, info


def _perish_related(battle, action):
    """DDQN analysis tag (context.md 8.1): Perish Song chosen this step, or any active has a counter."""
    actives = [*battle.active_pokemon, *battle.opponent_active_pokemon]
    if any(mechanics.perish_count(m) is not None for m in actives):
        return True
    for slot, a in enumerate(action):
        mon = battle.active_pokemon[slot]
        if mon is not None and actions.is_move(a):
            moves = list(mon.moves)[:4]
            if actions.move_index(a) < len(moves) and moves[actions.move_index(a)] == "perishsong":
                return True
    return False


def make_env(env_name, split, seed, role="train", reward="baseline", opponent=config.OPPONENT, arm="env",
             n_per_team=None, team_ids=None, monitor=True, device="cpu"):
    """Build one wrapped env (context.md Section 4.3).

    env_name: "A" or "B". split: "train" = uniform random team per battle over teams 01-07 (seeded);
    "eval" = stratified over the held-out teams 08-10, n_per_team each (default N_EVAL / 3), fixed order;
    "all" = stratified over all 10 teams. team_ids overrides the team list of the split.
    role: "train" or "eval" (selects the account roles). arm: short tag for usernames (<= 6 chars).
    reward: "baseline" or "perish". opponent: an agent name from vgc.opponents.NAMES, or a pool (tuple of
    names, or dict name -> weight); default config.OPPONENT. With a pool, training draws an agent per battle
    (seeded) and "eval"/"all" cycle through the agents within each team's block.
    """
    if env_name not in config.ENVS or split not in SPLITS:
        raise ValueError(f"env_name {env_name!r} / split {split!r}")
    agent_role, opp_role = ROLE_ACCOUNTS[role]
    prefix = f"{arm[:6]}{env_name}{seed}"  # config.account_name keeps names unique within the process
    env = PerishDoublesEnv(
        account_configuration1=AccountConfiguration(config.account_name(prefix, agent_role), None),
        account_configuration2=AccountConfiguration(config.account_name(prefix, opp_role), None),
        battle_format=config.BATTLE_FORMAT,
        server_configuration=config.SERVER_CONFIGURATION,
        team=teamsheet.read_team(config.OUR_TEAM_FILE),
        choose_on_teampreview=False,
        accept_open_team_sheet=True,
        log_level=40,
        strict=True,
    )
    if split == "train":
        opp_teams = RandomOpponentTeambuilder(env_name, seed, team_ids, pool=opponent)
    else:
        ids = team_ids or (config.EVAL_TEAMS[env_name] if split == "eval" else tuple(config.ENV_TEAM_FILES[env_name]))
        opp_teams = StratifiedOpponentTeambuilder(ids, n_per_team or config.N_EVAL // len(ids), pool=opponent)
    env.agent2.update_team(opp_teams)
    env.agent1.teampreview = fixed_teampreview
    env.agent2.teampreview = fixed_teampreview
    pool = parse_pool(opponent)
    players = {name: make_opponent(name, start_listening=False, device=device, seed=1000 * seed + i)
               for i, (name, _) in enumerate(pool)}
    first = next(iter(players.values()))
    wrapped = PerishEnv(SingleAgentWrapper(env, first), reward, opp_teams, players)
    wrapped.meta = dict(env=env_name, split=split, seed=seed, role=role, reward=reward, opponent=pool_label(opponent),
                        opponent_pool=pool,
                        accounts=(env.agent1.username, env.agent2.username))
    if monitor:
        from stable_baselines3.common.monitor import Monitor
        return Monitor(wrapped)
    return wrapped
