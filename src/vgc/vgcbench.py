"""Single entry point to VGC-Bench's code (submodule third_party/vgc-bench, pinned at bb493b6).

VGC-Bench is not pip-installed: we only need its observation embedding and network, not its training
stack (open-spiel, transformers, imitation). Its utils module opens data/*.json relative to the current
directory at import, so the import runs with the submodule as the working directory (NOTES.md).
"""

import os
import sys

from vgc import config

_root = str(config.VGCBENCH_DIR)
if not os.path.isdir(os.path.join(_root, "vgc_bench")):
    raise ImportError(f"VGC-Bench submodule missing at {_root}: run `git submodule update --init`")
if _root not in sys.path:
    sys.path.insert(0, _root)

_cwd = os.getcwd()
os.chdir(_root)
try:
    from vgc_bench.src import utils  # noqa: E402
    from vgc_bench.src.policy import AttentionExtractor, MaskedActorCriticPolicy  # noqa: E402
    from vgc_bench.src.policy_player import PolicyPlayer  # noqa: E402
finally:
    os.chdir(_cwd)

ACT_LEN = utils.act_len
CHUNK_LEN = utils.chunk_obs_len  # floats per Pokemon chunk in VGC-Bench's observation
N_CHUNKS = 12  # 6 ours + 6 theirs
OBS_LEN = N_CHUNKS * CHUNK_LEN
GLOB_LEN = utils.glob_obs_len
SIDE_LEN = utils.side_obs_len
EMBED_START = GLOB_LEN + SIDE_LEN  # ability id, item id, 4 move ids follow
VOCAB_SIZES = dict(abilities=len(utils.abilities), items=len(utils.items), moves=len(utils.moves))

assert ACT_LEN == config.ACT_LEN, (ACT_LEN, config.ACT_LEN)

embed_battle = PolicyPlayer.embed_battle

__all__ = ["AttentionExtractor", "MaskedActorCriticPolicy", "PolicyPlayer", "embed_battle", "utils"]
