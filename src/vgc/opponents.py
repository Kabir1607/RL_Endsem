"""Opponent players. Every opponent is a poke-env Player; make_env uses its choose_move only
(start_listening=False), H1 and the ladder script let it play on the server itself.

Names:
    random, maxbp, heuristic       poke-env baselines (heuristic = SimpleHeuristicsPlayer)
    bc                             VGC-Bench behaviour-cloning policy (human Showdown logs)
    bcsp<k>                        VGC-Bench self-play policy initialised from BC, after k x 983,040 steps

The VGC-Bench checkpoints come from the HuggingFace repo cameronangliss/vgc-bench-models at revision
CHECKPOINT_REVISION (the last one whose observation layout matches our pinned VGC-Bench; NOTES.md).
They are loaded into a freshly built MaskedActorCriticPolicy with torch.load(weights_only=True), never
with PPO.load (which would unpickle the downloaded file). Policies sample from their action distribution
(deterministic=False), as in VGC-Bench's own cross-play evaluation, so they are not trivially exploitable.
Their sampling uses a private, seeded torch RNG state (IsolatedPolicyPlayer), so an opponent never
advances the learner's random stream and is reproducible from its seed.
"""

import io
import zipfile

import numpy as np
import torch
from gymnasium.spaces import Box, Dict, MultiDiscrete
from poke_env.player import MaxBasePowerPlayer, RandomPlayer, SimpleHeuristicsPlayer

from vgc import config, vgcbench

HF_REPO = "cameronangliss/vgc-bench-models"
CHECKPOINT_REVISION = "c15e5bc11e85"  # "Add reg_all self-play model checkpoints", 2026-05-29 (prefix of full sha)
SP_STEP_UNIT = 983_040  # VGC-Bench save interval
CHECKPOINTS = {
    "bc": "results/saves_bc/seed1/100.zip",
    **{f"bcsp{k}": f"results/saves_bc_sp/reg_all/seed1/{k * SP_STEP_UNIT}.zip" for k in (1, 5, 20, 50, 70, 100)},
}
BASELINES = {"random": RandomPlayer, "maxbp": MaxBasePowerPlayer, "heuristic": SimpleHeuristicsPlayer}
NAMES = tuple(BASELINES) + tuple(CHECKPOINTS)


def checkpoint_path(name):
    return config.MODELS_DIR / CHECKPOINTS[name].replace("/", "_")


def policy_spaces():
    obs_space = Dict({
        "observation": Box(-1, vgcbench.VOCAB_SIZES["moves"], shape=(vgcbench.OBS_LEN,), dtype=np.float32),
        "action_mask": Box(0, 1, shape=(2 * config.ACT_LEN,), dtype=np.int64),
    })
    return obs_space, MultiDiscrete([config.ACT_LEN, config.ACT_LEN])


def load_vgcbench_policy(path, device="cpu"):
    """VGC-Bench MaskedActorCriticPolicy with the weights of a saved SB3 PPO zip (weights only)."""
    obs_space, act_space = policy_spaces()
    policy = vgcbench.MaskedActorCriticPolicy(
        obs_space, act_space, lambda _: 0.0, d_model=config.NET_ARCH["d_model"], choose_on_teampreview=True)
    with zipfile.ZipFile(path) as zf:
        state = torch.load(io.BytesIO(zf.read("policy.pth")), map_location=device, weights_only=True)
    policy.load_state_dict(state, strict=True)
    policy.to(device)
    policy.set_training_mode(False)
    return policy


class IsolatedPolicyPlayer(vgcbench.PolicyPlayer):
    """PolicyPlayer that samples with its own CPU torch RNG state, restoring the caller's afterwards."""

    def __init__(self, *args, seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        self._rng_state = torch.Generator().manual_seed(seed).get_state()

    def choose_move(self, battle):
        caller = torch.get_rng_state()
        torch.set_rng_state(self._rng_state)
        try:
            return super().choose_move(battle)
        finally:
            self._rng_state = torch.get_rng_state()
            torch.set_rng_state(caller)


def make_opponent(name, battle_format=config.BATTLE_FORMAT, device="cpu", seed=0, **player_kwargs):
    """A Player for `name`. player_kwargs go to the Player constructor (accounts, start_listening, ...).
    Policy opponents run on `device` (keep "cpu": their RNG isolation covers the CPU generator only)."""
    if name in BASELINES:
        return BASELINES[name](battle_format=battle_format, **player_kwargs)
    if name not in CHECKPOINTS:
        raise ValueError(f"unknown opponent {name!r}; known: {NAMES}")
    path = checkpoint_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python scripts/download_models.py`")
    policy = load_vgcbench_policy(path, device)
    return IsolatedPolicyPlayer(policy=policy, deterministic=False, battle_format=battle_format, seed=seed,
                                **player_kwargs)
