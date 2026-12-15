"""Add worker account metadata to upstream run records."""

from stable_baselines3.common.vec_env import VecEnv

from vgc.recorder import RunRecorder


class WorkerAccounts:
    def __init__(self, vec_env):
        self.meta = {"accounts": [list(meta["accounts"]) for meta in vec_env.get_attr("meta")]}

    def get_wrapper_attr(self, name):
        return getattr(self, name)


class PPORunRecorder(RunRecorder):
    def write_run_config(self, hyperparameters, train_env=None, extra=None):
        if isinstance(train_env, VecEnv):
            train_env = WorkerAccounts(train_env)
        return super().write_run_config(hyperparameters, train_env=train_env, extra=extra)
