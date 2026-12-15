"""Configurable PPO learner built on the upstream masked policy."""

from vgc import config
from vgc.net import PerishAttentionExtractor, PerishPolicy, device


class TunableExtractor(PerishAttentionExtractor):
    def __init__(self, *args, embed_len, num_heads, num_layers, **kwargs):
        # The pinned VGC-Bench constructor reads these dimensions from the instance.
        self.embed_len = embed_len
        self.num_heads = num_heads
        self.embed_layers = num_layers
        super().__init__(*args, **kwargs)


class TunablePolicy(PerishPolicy):
    def __init__(self, *args, embed_len=config.NET_ARCH["embed_len"], num_heads=config.NET_ARCH["num_heads"],
                 num_layers=config.NET_ARCH["num_layers"], **kwargs):
        self.architecture = dict(embed_len=embed_len, num_heads=num_heads, num_layers=num_layers)
        super().__init__(*args, **kwargs)

    def make_features_extractor(self):
        return TunableExtractor(self.observation_space, **self.features_extractor_kwargs, **self.architecture)


def ppo_policy_kwargs(architecture):
    return {**config.NET_ARCH, **architecture, "choose_on_teampreview": False}
