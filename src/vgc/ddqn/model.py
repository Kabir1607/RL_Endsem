"""Branching dueling Q-network (Tavakoli et al. 2018) on the shared VGC-Bench Transformer torso.

    h = PerishAttentionExtractor(s)                   same class and size as the PPO arms (invariant 10)
    Q_d(s, a) = V(h) + A_d(h, a) - mean_{a' legal_d(s)} A_d(h, a')      d = slot 1, slot 2

V is one Linear(256, 1); A_1, A_2 are Linear(256, 107) each (linear heads, like PPO's). The advantage mean
runs over the slot's legal actions in that state, so illegal advantages never move a legal Q-value.
Joint actions are never enumerated.
"""

import torch
from torch import nn

from vgc import config, net


class BranchingDuelingQ(nn.Module):
    def __init__(self, observation_space=None, d_model=config.NET_ARCH["d_model"], act_len=config.ACT_LEN):
        super().__init__()
        self.torso = net.make_extractor(observation_space)
        self.value = nn.Linear(d_model, 1)
        self.advantages = nn.ModuleList(nn.Linear(d_model, act_len) for _ in range(config.N_SLOTS))

    def forward(self, obs, mask):
        """obs: (B, OBS_LEN) float; mask: (B, 2, 107) bool. Returns Q: (B, 2, 107).

        Q of illegal actions is defined but meaningless: always select with a mask (agent.masked_argmax).
        A slot with no legal action (terminal rows) gets mean 0 instead of NaN.
        """
        h = self.torso({"observation": obs})
        v = self.value(h)  # (B, 1)
        adv = torch.stack([head(h) for head in self.advantages], dim=1)  # (B, 2, 107)
        m = mask.to(adv.dtype)
        mean = (adv * m).sum(-1, keepdim=True) / m.sum(-1, keepdim=True).clamp(min=1.0)
        return v.unsqueeze(-1) + adv - mean
