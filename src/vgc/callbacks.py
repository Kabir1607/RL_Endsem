"""SB3 callbacks that feed a RunRecorder (PPO-family arms).

    rec = RunRecorder("ppo", "A", "baseline", seed)
    model = PPO(PerishPolicy, env, gamma=config.GAMMA, policy_kwargs=net.ppo_policy_kwargs(), seed=seed, ...)
    rec.write_run_config(hyperparameters, train_env=env)
    model.learn(config.TOTAL_STEPS, callback=[TrainEpisodeLogger(rec), EvalCurveCallback(rec)])
    rec.close()
"""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from vgc import config, net


def greedy_policy_fn(model):
    """Deterministic policy_fn(obs, mask) for a model with PerishPolicy, or an sb3-contrib MaskablePPO."""
    if isinstance(model.policy, net.PerishPolicy):
        return net.policy_fn(model)

    def act(obs, mask):  # MaskablePPO with a MultiInput policy
        action, _ = model.predict(obs, action_masks=np.asarray(mask, dtype=bool), deterministic=True)
        return np.asarray(action, dtype=np.int64)
    return act


class TrainEpisodeLogger(BaseCallback):
    """One train_episodes.csv row at the end of every training battle."""

    def __init__(self, recorder):
        super().__init__()
        self.recorder = recorder

    def _on_step(self):
        for info in self.locals["infos"]:
            if "battle_end" in info:
                self.recorder.episode_end(self.num_timesteps, info["battle_end"])
        return True


class EvalCurveCallback(BaseCallback):
    """Evaluates at step 0 and every eval_freq steps, stops training at exactly total_steps, and (if final)
    runs the final evaluation when training ends."""

    def __init__(self, recorder, total_steps=config.TOTAL_STEPS, eval_freq=config.EVAL_FREQ, final=True,
                 n_final=config.N_FINAL_EVAL, verbose=1):
        super().__init__(verbose)
        if total_steps % eval_freq:
            raise ValueError(f"total_steps {total_steps} must be a multiple of eval_freq {eval_freq}")
        self.recorder = recorder
        self.total_steps = total_steps
        self.eval_freq = eval_freq
        self.final = final
        self.n_final = n_final

    def _on_training_start(self):
        self._evaluate()

    def _on_step(self):
        if self.num_timesteps % self.eval_freq == 0:
            self._evaluate()
        return self.num_timesteps < self.total_steps

    def _on_training_end(self):
        if self.final:
            row = self.recorder.final(self.num_timesteps, greedy_policy_fn(self.model), self.n_final)
            if self.verbose:
                print(f"[final] step {self.num_timesteps}: win rate {row['win_rate']:.3f} "
                      f"[{row['wilson_low']:.3f}, {row['wilson_high']:.3f}] n={row['eval_n']}", flush=True)

    def _evaluate(self):
        row = self.recorder.evaluate(self.num_timesteps, greedy_policy_fn(self.model), self.model.save)
        for key in ("win_rate", "wilson_low", "wilson_high", "perish_use_rate"):
            self.logger.record(f"eval/{key}", row[key])
        if self.verbose:
            print(f"[eval] step {self.num_timesteps}: win rate {row['win_rate']:.3f} "
                  f"[{row['wilson_low']:.3f}, {row['wilson_high']:.3f}] perish use {row['perish_use_rate']:.2f}",
                  flush=True)
