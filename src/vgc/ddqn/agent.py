"""Double DQN agent with branching dueling heads (docs/DDQN_PLAN.md Section 3).

Acting: slot 1 = masked argmax of Q_1; slot 2 = masked argmax of Q_2 over actions.slot2_mask(mask, a_1)
(the joint-legality rule shared with the PPO policy and the env). epsilon-greedy per slot: with probability
epsilon a slot takes a uniformly random action from the same masked set.

Targets (n-step Double DQN, per branch, D = 2 slots):
    a*_1 = argmax_{legal_1(s')} Q_1^online(s'),  a*_2 = argmax_{slot2_mask(mask(s'), a*_1)} Q_2^online(s')
    y    = R + gamma^k (1 - terminated) * (1/D) sum_d Q_d^target(s', a*_d)
    loss = mean_i w_i * mean_d Huber(Q_d^online(s, a_d) - y)
TD priorities for PER: mean_d |Q_d^online(s, a_d) - y|. Target network: Polyak, tau per gradient step.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from vgc import actions, config
from vgc.ddqn.model import BranchingDuelingQ

ACT_LEN = config.ACT_LEN
# Plain-math attention kernel: same computation as PyTorch's default "efficient" kernel, which is built for long
# sequences; for 13 tokens the math kernel is ~6% faster per update on the RTX 3050 (docs/DDQN_PLAN.md).
ATTENTION = [SDPBackend.MATH]
FLOAT_KEYS = ("obs", "next_obs", "returns", "discounts", "weights")


@dataclass(frozen=True)
class DDQNSettings:
    """Every hyperparameter of a run (from config.py; the smoke profile only shortens the run)."""

    profile: str = "main"
    per: bool = False
    total_steps: int = config.TOTAL_STEPS
    capacity: int = config.DDQN_BUFFER_CAPACITY
    n_step: int = config.DDQN_N_STEP
    learning_starts: int = config.DDQN_LEARNING_STARTS
    train_freq: int = config.DDQN_TRAIN_FREQ
    batch_size: int = config.DDQN_BATCH_SIZE
    lr: float = config.DDQN_LR
    grad_clip: float = config.DDQN_GRAD_CLIP
    tau: float = config.DDQN_TAU
    gamma: float = config.GAMMA
    eps_start: float = config.DDQN_EPS_START
    eps_end: float = config.DDQN_EPS_END
    eps_fraction: float = config.DDQN_EPS_FRACTION
    per_alpha: float = config.PER_ALPHA
    per_beta_start: float = config.PER_BETA_START
    per_beta_end: float = config.PER_BETA_END
    per_eps: float = config.PER_EPS
    huber_delta: float = config.DDQN_HUBER_DELTA
    obs_dtype: str = config.DDQN_OBS_DTYPE
    eval_freq: int = config.EVAL_FREQ
    n_eval: int = config.N_EVAL
    n_final: int = config.N_FINAL_EVAL
    log_freq: int = config.DDQN_LOG_FREQ

    @classmethod
    def for_profile(cls, profile, per=False):
        base = cls(per=per)
        if profile == "main":
            return base
        if profile == "smoke":  # a short live run through the whole pipeline; not a result
            return replace(base, profile="smoke", total_steps=2_000, capacity=2_000, learning_starts=200,
                           eval_freq=1_000, n_eval=12, n_final=12, log_freq=200)
        if profile == "sanity":  # context.md 8.3: 50k steps, then evaluate against random / maxbp
            return replace(base, profile="sanity", total_steps=50_000, capacity=50_000)
        raise ValueError(f"unknown profile {profile!r}")

    def epsilon(self, step):
        """Linear from eps_start to eps_end over the first eps_fraction of the run (step counts from 0)."""
        frac = min(step / (self.eps_fraction * self.total_steps), 1.0)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def beta(self, step):
        frac = min(step / self.total_steps, 1.0)
        return self.per_beta_start + frac * (self.per_beta_end - self.per_beta_start)

    def hyperparameters(self):
        return {**asdict(self), "algorithm": "double_dqn_branching_dueling" + ("_per" if self.per else ""),
                "net": dict(config.NET_ARCH, heads="dueling V + A_1 + A_2 (linear)"), "optimizer": "Adam",
                "loss": "Huber", "slot2_conditioned_on_slot1": True,
                "per_priority": "mean over slots of |td|" if self.per else None}


# ---------- masked selection (numpy for acting, torch for targets) ----------


def masked_argmax(q, legal):
    """Index of the largest q among legal entries (first index on ties). legal must not be empty."""
    if not legal.any():
        raise ValueError("no legal action")
    return int(np.flatnonzero(legal)[np.argmax(q[legal])])


def select_actions(q, mask, epsilon, rng):
    """Joint action from Q (2, 107) and mask (214,) or (2, 107): masked argmax per slot, slot 2 given slot 1,
    each slot replaced by a uniform legal action with probability epsilon."""
    mask2 = actions.split(mask)
    legal1 = mask2[0]
    a1 = int(rng.choice(np.flatnonzero(legal1))) if rng.random() < epsilon else masked_argmax(q[0], legal1)
    legal2 = actions.slot2_mask(mask2, a1)
    if not legal2.any():
        legal2 = mask2[1]
    a2 = int(rng.choice(np.flatnonzero(legal2))) if rng.random() < epsilon else masked_argmax(q[1], legal2)
    return np.array([a1, a2], dtype=np.int64)


def slot2_mask_torch(mask, a1):
    """Batched actions.slot2_mask: mask (B, 2, 107) bool, a1 (B,) long -> (B, 107) bool."""
    m1, m = mask[:, 0], mask[:, 1].clone()
    idx = torch.arange(ACT_LEN, device=mask.device).unsqueeze(0)
    a1c = a1.unsqueeze(1)
    forced_pass = m1[:, 0] & (m1.sum(1) == 1)
    m &= ~((idx == 0) & (a1c == 0) & ~forced_pass.unsqueeze(1))
    m &= ~((idx == a1c) & (a1c >= 1) & (a1c <= 6))
    for lo, hi in ((27, 47), (47, 67), (67, 87), (87, 107)):
        m &= ~((idx >= lo) & (idx < hi) & (a1c >= lo) & (a1c < hi))
    empty = ~m.any(1)
    return torch.where(empty.unsqueeze(1), mask[:, 1], m)


def masked_argmax_torch(q, legal):
    """Row-wise argmax over legal entries; every row must have a legal entry."""
    if not legal.any(1).all():
        raise ValueError("a row has no legal action")
    return q.masked_fill(~legal, -torch.inf).argmax(1)


def greedy_joint_torch(q, mask):
    """Batched greedy joint action from Q (B, 2, 107) and mask (B, 2, 107)."""
    a1 = masked_argmax_torch(q[:, 0], mask[:, 0])
    a2 = masked_argmax_torch(q[:, 1], slot2_mask_torch(mask, a1))
    return torch.stack([a1, a2], dim=1)


# ---------- agent ----------


class DDQNAgent:
    def __init__(self, settings, device, rng, observation_space=None):
        self.settings = settings
        self.device = device
        self.rng = rng  # exploration
        self.online = BranchingDuelingQ(observation_space).to(device)
        self.target = deepcopy(self.online).to(device)
        self.target.requires_grad_(False)
        self.target.eval()
        # fused Adam: one kernel for all parameters (same algorithm as torch.optim.Adam)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=settings.lr, fused=device.type == "cuda")
        self._online_params = list(self.online.parameters())
        self._target_params = list(self.target.parameters())
        self.updates = 0
        self._last = None  # diagnostics of the latest update, as GPU tensors (read in diagnostics())
        self._pinned = {}  # key -> two pinned host buffers, used alternately (see to_torch)
        self._flip = 0
        self._nonfinite = torch.zeros((), dtype=torch.bool, device=device)

    def _tensors(self, obs, mask):
        o = torch.as_tensor(np.asarray(obs), device=self.device).float().reshape(1, -1)
        m = torch.as_tensor(np.asarray(mask, dtype=bool).reshape(1, 2, ACT_LEN), device=self.device)
        return o, m

    @torch.no_grad()
    def q_values(self, obs, mask):
        """(2, 107) numpy Q of the online network for one observation."""
        self.online.eval()
        with sdpa_kernel(ATTENTION):
            q = self.online(*self._tensors(obs, mask))[0]
        if not torch.isfinite(q).all():
            raise FloatingPointError("non-finite Q-values")
        return q.cpu().numpy()

    def act(self, obs, mask, epsilon):
        return select_actions(self.q_values(obs, mask), mask, epsilon, self.rng)

    def greedy(self, obs, mask):
        """Deterministic policy for evaluation: policy_fn(obs, mask) with obs the env's observation dict."""
        x = obs["observation"] if isinstance(obs, dict) else obs
        return select_actions(self.q_values(x, mask), mask, 0.0, self.rng)

    def policy_fn(self):
        return self.greedy

    @staticmethod
    def _safe_next_mask(b):
        """A terminated row has an empty next mask; make it "all legal" so argmaxes are defined (its bootstrap
        term is multiplied by 0 anyway)."""
        nmask = b["next_mask"]
        return nmask | ~nmask.any(-1, keepdim=True)

    @torch.no_grad()
    def targets(self, b, q_on_next=None):
        """n-step Double-DQN targets y (B,) for a batch of torch tensors, with fixed shapes and no GPU->CPU
        sync. q_on_next: online Q at the next states if already computed (update() computes it in the same
        forward pass as Q at the current states)."""
        safe = self._safe_next_mask(b)
        if q_on_next is None:
            q_on_next = self.online(b["next_obs"], safe)
        a1 = q_on_next[:, 0].masked_fill(~safe[:, 0], -torch.inf).argmax(1)
        a2 = q_on_next[:, 1].masked_fill(~slot2_mask_torch(safe, a1), -torch.inf).argmax(1)
        q_t = self.target(b["next_obs"], safe)
        value = q_t.gather(2, torch.stack([a1, a2], 1).unsqueeze(-1)).squeeze(-1).mean(1)  # (1/D) sum_d
        return b["returns"] + b["discounts"] * value * (~b["terminated"]).float()

    def to_torch(self, batch):
        """Batch arrays -> device tensors. On CUDA, arrays go through pinned host buffers with non-blocking copies,
        so launching an update never waits for the GPU (pageable copies would block until the previous update
        finished). Two buffer sets alternate; acting synchronises every step, so a buffer is never refilled while
        its copy is still pending."""
        if self.device.type != "cuda":
            return {k: (torch.as_tensor(v).float() if k in FLOAT_KEYS else torch.as_tensor(v)) for k, v in batch.items()}
        self._flip ^= 1
        out = {}
        for k, v in batch.items():
            v = np.ascontiguousarray(v)
            bufs = self._pinned.get(k)
            if bufs is None or bufs[0].shape != v.shape or bufs[0].dtype != torch.from_numpy(v[:0]).dtype:
                bufs = [torch.empty(v.shape, dtype=torch.from_numpy(v[:0]).dtype).pin_memory() for _ in range(2)]
                self._pinned[k] = bufs
            buf = bufs[self._flip]
            buf.numpy()[...] = v
            t = buf.to(self.device, non_blocking=True)
            out[k] = t.float() if k in FLOAT_KEYS else t
        return out

    def update(self, batch, need_td=False):
        """One gradient step, launched without any GPU->CPU synchronisation, so the caller can step the env while
        the GPU computes. Returns |td| per transition as a GPU tensor if need_td (PER: read it with .cpu() later,
        e.g. after the env step), else None. Diagnostics stay on the GPU until diagnostics() is called."""
        with sdpa_kernel(ATTENTION):
            return self._update(batch, need_td)

    def _update(self, batch, need_td):
        s = self.settings
        b = self.to_torch(batch)
        self.online.train()
        y = self.targets(b)
        q = self.online(b["obs"], b["mask"])
        q_taken = q.gather(2, b["actions"].unsqueeze(-1)).squeeze(-1)  # (B, 2)
        td = q_taken - y.unsqueeze(1)
        per_slot = F.huber_loss(q_taken, y.unsqueeze(1).expand_as(q_taken), delta=s.huber_delta, reduction="none")
        loss = (b["weights"] * per_slot.mean(1)).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self._online_params, s.grad_clip)
        self._nonfinite |= ~(torch.isfinite(loss) & torch.isfinite(grad_norm))
        self.optimizer.step()
        self.soft_update()
        self.updates += 1
        td_abs = td.detach().abs().mean(1)
        self._last = dict(loss=loss.detach(), q_mean=q_taken.detach().mean(), target_mean=y.mean(),
                          td_abs_mean=td_abs.mean(), grad_norm=grad_norm.detach(), weight_mean=b["weights"].mean())
        return td_abs if need_td else None

    def diagnostics(self):
        """Latest update's diagnostics as floats; raises if any update so far had a non-finite loss/gradient."""
        if bool(self._nonfinite):
            raise FloatingPointError("non-finite DDQN loss or gradient")
        return {} if self._last is None else {k: float(v) for k, v in self._last.items()}

    @torch.no_grad()
    def soft_update(self):
        """target <- (1 - tau) target + tau online, for all parameters at once."""
        torch._foreach_lerp_(self._target_params, self._online_params, self.settings.tau)
