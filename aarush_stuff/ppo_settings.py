"""Resolve and validate the PPO learner and benchmark settings."""

import math
import re
import tomllib
from pathlib import Path

from vgc import config

LOCAL_ROOT = Path(__file__).resolve().parent
DEFAULT_PATH = LOCAL_ROOT / "ppo.toml"
SECTIONS = {
    "model": {"d_model", "num_layers", "num_heads", "embed_len"},
    "optimizer": {"learning_rate", "batch_size", "n_epochs", "gae_lambda", "clip_range", "ent_coef",
                  "vf_coef", "max_grad_norm", "normalize_advantage"},
    "rollout": {"steps_per_update", "workers"},
    "runtime": {"device", "learner_threads", "worker_threads"},
}
PROFILE_DEFAULTS = dict(total_steps=config.TOTAL_STEPS, eval_freq=config.EVAL_FREQ, n_eval=config.N_EVAL,
                        n_final=config.N_FINAL_EVAL, warmup_rollouts=0)


def _check_keys(values, allowed, name, require_all=False):
    if not isinstance(values, dict):
        raise ValueError(f"{name} must be a TOML table")
    unknown = values.keys() - allowed
    missing = allowed - values.keys() if require_all else set()
    if unknown or missing:
        raise ValueError(f"{name}: unexpected keys {sorted(unknown)}, missing keys {sorted(missing)}")


def load_settings(path, profile, variants, eval_cells):
    with path.open("rb") as handle:
        source = tomllib.load(handle)
    _check_keys(source, set(SECTIONS) | {"profiles", "variants"}, "PPO config", require_all=True)
    settings = {}
    for name, keys in SECTIONS.items():
        _check_keys(source[name], keys, name, require_all=True)
        settings[name] = source[name].copy()
    if not isinstance(source["variants"], dict) or not isinstance(source["profiles"], dict):
        raise ValueError("variants and profiles must be TOML tables")
    for name in variants:
        if name not in source["variants"] or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(f"unknown or invalid variant: {name}")
        variant = source["variants"][name]
        _check_keys(variant, set(SECTIONS), f"variant {name}")
        for section, values in variant.items():
            _check_keys(values, SECTIONS[section], f"variant {name}.{section}")
            settings[section].update(values)
    if profile not in source["profiles"]:
        raise ValueError(f"missing PPO profile: {profile}")
    overrides = source["profiles"][profile]
    _check_keys(overrides, set(SECTIONS) | PROFILE_DEFAULTS.keys(), f"profile {profile}")
    for section in SECTIONS.keys() & overrides.keys():
        _check_keys(overrides[section], SECTIONS[section], f"profile {profile}.{section}")
        settings[section].update(overrides[section])
    budget = {key: overrides.get(key, value) for key, value in PROFILE_DEFAULTS.items()}
    for key in ("n_eval", "n_final"):
        if budget[key] == 0:
            budget[key] = eval_cells
    settings["budget"] = budget
    _validate(settings, profile, eval_cells)
    return settings


def _validate(settings, profile, eval_cells):
    model, optimizer = settings["model"], settings["optimizer"]
    rollout, runtime, budget = settings["rollout"], settings["runtime"], settings["budget"]
    integers = {**model, **rollout, "batch_size": optimizer["batch_size"], "n_epochs": optimizer["n_epochs"],
                "learner_threads": runtime["learner_threads"], "worker_threads": runtime["worker_threads"],
                "total_steps": budget["total_steps"]}
    for name, value in integers.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if model["d_model"] % model["num_heads"]:
        raise ValueError("Transformer d_model must be divisible by num_heads")
    steps = rollout["steps_per_update"]
    if steps < 2 or steps % rollout["workers"] or steps % optimizer["batch_size"]:
        raise ValueError("steps_per_update must be at least 2 and divisible by workers and batch_size")
    if optimizer["normalize_advantage"] and optimizer["batch_size"] < 2:
        raise ValueError("advantage normalization requires batch_size of at least 2")
    if type(optimizer["normalize_advantage"]) is not bool:
        raise ValueError("normalize_advantage must be true or false")
    for key in ("learning_rate", "clip_range", "max_grad_norm", "ent_coef", "vf_coef", "gae_lambda"):
        value = optimizer[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite nonnegative number")
    if any(optimizer[key] == 0 for key in ("learning_rate", "clip_range", "max_grad_norm")):
        raise ValueError("learning_rate, clip_range and max_grad_norm must be positive")
    if optimizer["gae_lambda"] > 1:
        raise ValueError("gae_lambda must be between 0 and 1")
    if budget["total_steps"] % steps:
        raise ValueError("total_steps must be a multiple of steps_per_update")
    if profile == "benchmark":
        warmup = budget["warmup_rollouts"]
        if type(warmup) is not int or not 0 <= warmup < budget["total_steps"] // steps:
            raise ValueError("benchmark warmup_rollouts must leave at least one measured rollout")
    else:
        interval = budget["eval_freq"]
        if type(interval) is not int or interval < steps or interval % steps or budget["total_steps"] % interval:
            raise ValueError("eval_freq must be a multiple of steps_per_update and divide total_steps")
        for key in ("n_eval", "n_final"):
            if type(budget[key]) is not int or budget[key] <= 0 or budget[key] % eval_cells:
                raise ValueError(f"{key} must be a positive multiple of {eval_cells} held-out cells")
