"""The network every arm uses (context.md invariant 10, Section 8.2).

Feature extractor: VGC-Bench's AttentionExtractor (3-layer Transformer over 12 Pokemon tokens plus a CLS
token, d_model 256, 4 heads, 32-wide embeddings of ability/item/move ids), unchanged except that its input
projection is sized from the observation: our encoder appends encoder.EXTRA_LEN features to every chunk,
so each token has vgcbench.CHUNK_LEN + EXTRA_LEN floats instead of CHUNK_LEN.

    PerishAttentionExtractor   the torso; DDQN builds its dueling heads on it
    PerishPolicy               VGC-Bench's MaskedActorCriticPolicy on that torso, for SB3's PPO:
                               separate actor/critic extractors, linear heads, masked logits, slot 2
                               masked given slot 1 (actions.slot2_mask is the same rule)

PerishPolicy fixes one gap of the original: SB3's predict() goes through get_distribution(), which is
not masked; here predict() uses the masked forward(), so model.predict(obs, deterministic=True) only
returns legal joint actions. Use plain stable_baselines3.PPO with PerishPolicy (not MaskablePPO: the
masking lives inside the policy, as in VGC-Bench).
"""

import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn

from vgc import config, encoder, vgcbench

assert vgcbench.AttentionExtractor.embed_len == config.NET_ARCH["embed_len"]
assert vgcbench.AttentionExtractor.num_heads == config.NET_ARCH["num_heads"]
assert vgcbench.AttentionExtractor.embed_layers == config.NET_ARCH["num_layers"]


class PerishAttentionExtractor(vgcbench.AttentionExtractor):
    """AttentionExtractor whose token projection takes the chunk length found in the observation space."""

    def __init__(self, observation_space, d_model=config.NET_ARCH["d_model"], choose_on_teampreview=False):
        super().__init__(observation_space, d_model, choose_on_teampreview)
        obs_len = observation_space["observation"].shape[0]
        if obs_len % vgcbench.N_CHUNKS:
            raise ValueError(f"observation length {obs_len} is not a multiple of {vgcbench.N_CHUNKS} chunks")
        chunk_len = obs_len // vgcbench.N_CHUNKS
        self.chunk_len = chunk_len
        self.pokemon_proj = nn.Linear(chunk_len + 6 * (self.embed_len - 1), d_model)


class PerishPolicy(vgcbench.MaskedActorCriticPolicy):
    """VGC-Bench's masked actor-critic policy on PerishAttentionExtractor."""

    def __init__(self, *args, d_model=config.NET_ARCH["d_model"], choose_on_teampreview=False, **kwargs):
        # Same body as MaskedActorCriticPolicy.__init__, with our extractor class.
        self.choose_on_teampreview = choose_on_teampreview
        self.actor_grad = True
        self.debug = False
        ActorCriticPolicy.__init__(
            self,
            *args,
            **kwargs,
            net_arch=[],
            activation_fn=nn.ReLU,
            features_extractor_class=PerishAttentionExtractor,
            features_extractor_kwargs={"d_model": d_model, "choose_on_teampreview": choose_on_teampreview},
            share_features_extractor=False,
        )

    def _predict(self, observation, deterministic=False):
        actions, _, _ = self.forward(observation, deterministic=deterministic)
        return actions

    def get_dist_from_logits(self, action_logits, mask, action=None):
        """As VGC-Bench's, but if restricting slot 2 given slot 1 leaves slot 2 nothing legal, slot 2 keeps
        its own mask (all -inf logits would give NaN); the env's resolve_joint then fixes the pair."""
        if action is not None:
            updated = self._update_mask(mask, action)
            empty = updated[:, config.ACT_LEN:].sum(1) == 0
            if empty.any():
                updated = torch.where(empty.unsqueeze(1), mask, updated)
            mask = updated
        return super().get_dist_from_logits(action_logits, mask, None)


def ppo_policy_kwargs():
    """policy_kwargs for PPO(PerishPolicy, env, policy_kwargs=ppo_policy_kwargs(), ...)."""
    return dict(d_model=config.NET_ARCH["d_model"], choose_on_teampreview=False)


def make_extractor(observation_space=None):
    """The torso alone (DDQN). Output: (batch, d_model)."""
    from vgc.env import OBSERVATION_SPACE
    return PerishAttentionExtractor(observation_space or OBSERVATION_SPACE, config.NET_ARCH["d_model"])


def device(name=config.DEVICE):
    return torch.device(name if name != "cuda" or torch.cuda.is_available() else "cpu")


def policy_fn(model_or_policy, device_=None):
    """Greedy evaluation policy (obs, mask) -> int64 (2,) for an SB3 model or a PerishPolicy."""
    policy = getattr(model_or_policy, "policy", model_or_policy)

    def act(obs, mask):
        dev = device_ or policy.device
        batch = {
            "observation": torch.as_tensor(obs["observation"], device=dev).float().unsqueeze(0),
            "action_mask": torch.as_tensor(np.asarray(mask, dtype=np.float32), device=dev).unsqueeze(0),
        }
        with torch.no_grad():
            actions, _, _ = policy.forward(batch, deterministic=True)
        return actions.cpu().numpy()[0].astype(np.int64)

    return act


assert encoder.OBS_LEN % vgcbench.N_CHUNKS == 0
