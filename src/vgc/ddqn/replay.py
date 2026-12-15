"""Replay for the DDQN arm (docs/DDQN_PLAN.md Sections 4-5).

Storage: every observation is written once, in decision order, to a float16 table (with its (2, 107)
legal mask). n-step transitions are built online by a per-battle window and point into that table:

    transition i: obs row of s_t, joint action a_t, R = sum_{j<k} gamma^j r'_{t+j}, gamma^k,
                  row of s_{t+k} (or -1), terminated, perish tag

with k = n, or fewer at the end of a battle. A terminated battle does not bootstrap (row -1); a battle cut
at the step cap bootstraps from its final state, stored as one extra row. Capacity is the step budget, so
nothing is ever overwritten (asserted), and a transition's rows can never be recycled.

UniformReplay samples transitions uniformly. PrioritizedReplay samples them proportionally to
p_i = (|delta_i| + eps)^alpha with stratified segments (Schaul et al. 2016) from a sum-tree, and returns
importance weights w_i = (N P(i))^-beta / max_{j in batch} w_j. Normalising by the batch maximum (as in
Dopamine and rlax) rather than the buffer maximum was decided on 2026-12-15: with the buffer maximum, one
near-zero-error transition makes every other weight tiny (mean weight 0.007 in a smoke run), which would
shrink the PER arm's effective learning rate ~100x relative to the uniform arm and confound H2.
The perish tag is stored for analysis only; it never affects sampling.
"""

from collections import deque

import numpy as np

from vgc import config, encoder

ACT_LEN = config.ACT_LEN


class SumMinTree:
    """Binary sum-tree and min-tree over `capacity` leaves (power-of-two layout, leaves at [size, 2 size))."""

    def __init__(self, capacity):
        size = 1
        while size < capacity:
            size *= 2
        self.size = size
        self.capacity = capacity
        self.sums = np.zeros(2 * size, dtype=np.float64)
        self.mins = np.full(2 * size, np.inf, dtype=np.float64)

    def update(self, idx, values):
        """Set leaves idx (int array) to values (> 0), then repair the ancestors."""
        idx = np.asarray(idx, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64)
        if np.any(values <= 0) or not np.all(np.isfinite(values)):
            raise ValueError("priorities must be finite and > 0")
        # last write wins for duplicate indices (as in a sequential loop)
        _, last = np.unique(idx[::-1], return_index=True)
        keep = len(idx) - 1 - last
        idx, values = idx[keep], values[keep]
        pos = idx + self.size
        self.sums[pos] = values
        self.mins[pos] = values
        pos //= 2
        while pos[0] >= 1:
            pos = np.unique(pos)
            self.sums[pos] = self.sums[2 * pos] + self.sums[2 * pos + 1]
            self.mins[pos] = np.minimum(self.mins[2 * pos], self.mins[2 * pos + 1])
            pos //= 2
            if pos[0] == 0:
                break

    @property
    def total(self):
        return self.sums[1]

    @property
    def min(self):
        return self.mins[1]

    def leaf(self, idx):
        return self.sums[np.asarray(idx) + self.size]

    def find(self, prefix):
        """Leaf indices whose cumulative-sum interval contains each prefix value (vectorised descent)."""
        prefix = np.asarray(prefix, dtype=np.float64).copy()
        node = np.ones(len(prefix), dtype=np.int64)
        while node[0] < self.size:
            left = 2 * node
            go_right = prefix >= self.sums[left]
            prefix = np.where(go_right, prefix - self.sums[left], prefix)
            node = np.where(go_right, left + 1, left)
        return np.minimum(node - self.size, self.capacity - 1)


class Replay:
    """Shared storage and n-step construction; subclasses choose how to sample."""

    def __init__(self, capacity, n_step=config.DDQN_N_STEP, gamma=config.GAMMA, rng=None,
                 obs_len=encoder.OBS_LEN, obs_dtype=config.DDQN_OBS_DTYPE,
                 max_episode_steps=config.MAX_EPISODE_STEPS):
        self.capacity = capacity
        self.n = n_step
        self.gamma = gamma
        self.rng = rng if rng is not None else np.random.default_rng()
        rows = capacity + capacity // max_episode_steps + 2  # + one final row per truncated battle
        self.obs = np.zeros((rows, obs_len), dtype=obs_dtype)
        self.masks = np.zeros((rows, 2, ACT_LEN), dtype=bool)
        self.rows = 0
        self.obs_row = np.zeros(capacity, dtype=np.int64)
        self.next_row = np.full(capacity, -1, dtype=np.int64)
        self.actions = np.zeros((capacity, 2), dtype=np.int64)
        self.returns = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.zeros(capacity, dtype=np.float32)  # gamma^k
        self.terminated = np.zeros(capacity, dtype=bool)
        self.perish = np.zeros(capacity, dtype=bool)
        self.size = 0
        self._window = deque()
        self._current_row = None

    def __len__(self):
        return self.size

    # ---------- writing ----------

    def _write_row(self, obs, mask):
        if self.rows >= len(self.obs):
            raise OverflowError("replay observation table full (capacity must cover the step budget)")
        r = self.rows
        self.obs[r] = obs
        self.masks[r] = np.asarray(mask, dtype=bool).reshape(2, ACT_LEN)
        self.rows += 1
        return r

    def add(self, obs, mask, action, reward, next_obs, next_mask, terminated, truncated, perish=False):
        """One environment step: (s_t, mask_t, a_t, r'_t, s_{t+1}, mask_{t+1}). The step after a
        terminated or truncated one starts a new battle (its s_t is written as a new row)."""
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        if self._current_row is None:
            self._current_row = self._write_row(obs, mask)
        self._window.append((self._current_row, np.asarray(action, dtype=np.int64), float(reward), bool(perish)))
        done = terminated or truncated
        next_r = -1
        if not terminated:  # continuing, or truncated: s_{t+1} is needed for bootstrapping
            if not np.asarray(next_mask).reshape(2, ACT_LEN).any(axis=1).all():
                raise ValueError("a non-terminal next state needs a legal action in each slot")
            next_r = self._write_row(next_obs, next_mask)
        if len(self._window) == self.n and not done:
            self._emit(next_r, terminated=False)
        if done:
            while self._window:
                self._emit(next_r, terminated=terminated)
            self._current_row = None
        else:
            self._current_row = next_r

    def _emit(self, next_r, terminated):
        """Emit the transition of the oldest step in the window, bootstrapping from next_r."""
        if self.size >= self.capacity:
            raise OverflowError("replay full: capacity must be at least the number of training steps")
        k = len(self._window)
        ret = sum(self.gamma ** j * self._window[j][2] for j in range(k))
        row, action, _, perish = self._window.popleft()
        i = self.size
        self.obs_row[i] = row
        self.actions[i] = action
        self.returns[i] = ret
        self.discounts[i] = self.gamma ** k
        self.terminated[i] = terminated
        self.next_row[i] = -1 if terminated else next_r
        self.perish[i] = perish
        self.size += 1
        self._on_new(i)

    def _on_new(self, i):
        pass

    # ---------- reading ----------

    def batch(self, idx, weights=None):
        """Arrays for transitions idx. Terminal rows get zero next observations and masks."""
        idx = np.asarray(idx, dtype=np.int64)
        nxt = self.next_row[idx]
        has_next = nxt >= 0
        next_obs = np.zeros((len(idx), self.obs.shape[1]), dtype=self.obs.dtype)
        next_mask = np.zeros((len(idx), 2, ACT_LEN), dtype=bool)
        next_obs[has_next] = self.obs[nxt[has_next]]
        next_mask[has_next] = self.masks[nxt[has_next]]
        return dict(
            idx=idx,
            obs=self.obs[self.obs_row[idx]],
            mask=self.masks[self.obs_row[idx]],
            actions=self.actions[idx],
            returns=self.returns[idx],
            discounts=self.discounts[idx],
            terminated=self.terminated[idx],
            next_obs=next_obs,
            next_mask=next_mask,
            perish=self.perish[idx],
            weights=np.ones(len(idx), dtype=np.float32) if weights is None else weights.astype(np.float32),
        )

    def perish_share(self):
        return float(self.perish[:self.size].mean()) if self.size else float("nan")

    def sample(self, batch_size, beta=None):
        raise NotImplementedError

    def update_priorities(self, idx, td_abs):
        pass


class UniformReplay(Replay):
    def sample(self, batch_size, beta=None):
        if self.size < batch_size:
            raise ValueError("not enough transitions")
        return self.batch(self.rng.integers(0, self.size, size=batch_size))


class PrioritizedReplay(Replay):
    """Proportional prioritisation (Schaul et al. 2016) over the same storage."""

    def __init__(self, capacity, alpha=config.PER_ALPHA, eps=config.PER_EPS, **kwargs):
        super().__init__(capacity, **kwargs)
        self.alpha = alpha
        self.eps = eps
        self.tree = SumMinTree(capacity)
        self.max_priority = 1.0  # already raised to alpha

    def _on_new(self, i):
        self.tree.update([i], [self.max_priority])  # new transitions at max priority

    def sample(self, batch_size, beta=config.PER_BETA_START):
        if self.size < batch_size:
            raise ValueError("not enough transitions")
        total = self.tree.total
        segment = total / batch_size
        prefix = (np.arange(batch_size) + self.rng.random(batch_size)) * segment
        idx = self.tree.find(np.minimum(prefix, np.nextafter(total, 0)))
        idx = np.minimum(idx, self.size - 1)  # guard against float rounding at the right edge
        probs = self.tree.leaf(idx) / total
        weights = (self.size * probs) ** (-beta)
        return self.batch(idx, weights / weights.max())

    def update_priorities(self, idx, td_abs):
        p = (np.asarray(td_abs, dtype=np.float64) + self.eps) ** self.alpha
        self.tree.update(idx, p)
        self.max_priority = max(self.max_priority, float(p.max()))
