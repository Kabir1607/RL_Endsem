"""PPO architecture overrides and benchmark accounting without a Showdown server."""

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from vgc import config, vgcbench
from vgc.env import ACTION_SPACE, OBSERVATION_SPACE
from aarush_stuff.policy import TunablePolicy, ppo_policy_kwargs
from aarush_stuff.ppo_benchmark import BenchmarkPPO, TimedEnv, save_benchmark
from aarush_stuff.ppo_settings import DEFAULT_PATH, load_settings
from aarush_stuff.recording import PPORunRecorder
from aarush_stuff import train_ppo


class MaskedDecisions(gym.Env):
    observation_space = OBSERVATION_SPACE
    action_space = ACTION_SPACE
    meta = {"accounts": ("fake_agent", "fake_opponent")}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mask = np.zeros((2, config.ACT_LEN), dtype=np.int8)
        mask[:, 7:9] = 1
        return dict(observation=np.zeros(self.observation_space["observation"].shape, dtype=np.float32),
                    action_mask=mask.reshape(-1)), {}

    def step(self, action):
        assert all(choice in (7, 8) for choice in action)
        obs, _ = self.reset()
        return obs, float(action[0] == 7), False, False, {}


def test_ppo_profiles_resolve_worker_and_batch_sizes():
    benchmark = load_settings(DEFAULT_PATH, "benchmark", ["workers4", "narrow"], 12)
    assert benchmark["rollout"] == {"steps_per_update": 2000, "workers": 4}
    assert benchmark["model"]["d_model"] == 128
    assert benchmark["budget"]["warmup_rollouts"] == 1
    smoke = load_settings(DEFAULT_PATH, "smoke", ["workers2"], 12)
    assert smoke["rollout"] == {"steps_per_update": 32, "workers": 2}
    assert smoke["budget"]["total_steps"] == 64
    assert smoke["budget"]["n_eval"] == smoke["budget"]["n_final"] == 12
    pilot = load_settings(DEFAULT_PATH, "pilot", ["workers2"], 12)
    assert pilot["budget"]["n_eval"] == 48 and pilot["budget"]["n_final"] == 96


@pytest.mark.parametrize("reward", ("baseline", "perish"))
def test_ppo_worker_uses_selected_reward(monkeypatch, reward):
    monkeypatch.setattr(train_ppo, "make_env", lambda *args, **kwargs: kwargs["reward"])
    assert train_ppo.make_worker("A", 0, 1, None, reward=reward) == reward


@pytest.mark.parametrize("subprocess", (False, True))
def test_benchmark_counts_full_vector_rollouts_and_reloads_custom_policy(tmp_path, subprocess):
    factories = [MaskedDecisions, MaskedDecisions]
    vec_env = SubprocVecEnv(factories, start_method="spawn") if subprocess else DummyVecEnv(factories)
    env = TimedEnv(vec_env)
    architecture = dict(d_model=24, embed_len=8, num_heads=2, num_layers=1)
    try:
        model = BenchmarkPPO(TunablePolicy, env, n_steps=2, batch_size=4, n_epochs=1,
                             policy_kwargs=ppo_policy_kwargs(architecture), seed=0, device="cpu")
        model.learn(8)
        assert [row["step"] for row in model.timings] == [4, 8]
        summary = save_benchmark(tmp_path, model.timings, warmup_rollouts=1)
        assert summary["decisions"] == 4 and summary["measured_rollouts"] == 1
        assert 0 <= summary["env_step_seconds"] <= summary["rollout_seconds"]
        assert summary["decisions_per_second"] > 0
        recorder = PPORunRecorder("test", "A", "baseline", 0, eval_env=False, runs_dir=tmp_path)
        try:
            metadata = recorder.write_run_config({"n_steps": 2}, train_env=env)
            assert metadata["accounts"]["train"] == [list(MaskedDecisions.meta["accounts"])] * 2
        finally:
            recorder.close()
        model.save(tmp_path / "ppo")
        loaded = PPO.load(tmp_path / "ppo.zip", device="cpu")
        for extractor in (loaded.policy.pi_features_extractor, loaded.policy.vf_features_extractor):
            assert extractor.features_dim == 24
            assert extractor.ability_embed.embedding_dim == 8
            assert len(extractor.pokemon_encoder.layers) == 1
            assert extractor.pokemon_encoder.layers[0].self_attn.num_heads == 2
        assert vgcbench.AttentionExtractor.num_heads == config.NET_ARCH["num_heads"]
        action, _ = loaded.predict(env.reset(), deterministic=True)
        assert np.isin(action, (7, 8)).all()
    finally:
        env.close()
