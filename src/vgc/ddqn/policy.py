"""DDQN checkpoints: online weights + plain-Python metadata, loadable with torch.load(weights_only=True)
(numpy scalars are converted first: weights_only loading refuses them; midsem lesson)."""

from pathlib import Path

import numpy as np
import torch

from vgc.ddqn.agent import select_actions
from vgc.ddqn.model import BranchingDuelingQ


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_checkpoint(path, agent, step, meta):
    """Write <path>.pt atomically. path: run_dir/ckpt/step_<n> (the recorder's convention)."""
    path = Path(path).with_suffix(".pt")
    tmp = path.with_suffix(".tmp")
    torch.save({"state_dict": agent.online.state_dict(), "step": int(step), "meta": _plain(meta)}, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    model = BranchingDuelingQ().to(device)
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model, data


def load_policy(path, device="cpu"):
    """Greedy policy_fn(obs, mask) -> int64 (2,) from a checkpoint (same selection rule as training)."""
    model, _ = load_checkpoint(path, device)
    rng = np.random.default_rng(0)  # unused at epsilon 0

    @torch.no_grad()
    def policy(obs, mask):
        x = obs["observation"] if isinstance(obs, dict) else obs
        o = torch.as_tensor(np.asarray(x), device=device).float().reshape(1, -1)
        m = torch.as_tensor(np.asarray(mask, dtype=bool).reshape(1, 2, -1), device=device)
        return select_actions(model(o, m)[0].cpu().numpy(), mask, 0.0, rng)

    return policy
