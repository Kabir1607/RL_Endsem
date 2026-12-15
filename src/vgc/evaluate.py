"""Evaluation protocol (context.md Section 9), shared by every arm.

A policy is any function policy_fn(obs, mask) -> int64 (2,) that is greedy (deterministic). Evaluation
uses the held-out teams 08-10 only, stratified (n / 3 battles per team, fixed order), on its own env with
its own Showdown accounts, so it never touches the training env or the training step count.

    env = make_eval_env("A", seed=0, arm="ppo")            # once per run (logging in takes time)
    summary = evaluate(policy_fn, env=env, n=90)            # every EVAL_FREQ steps
    summary = evaluate(policy_fn, "A", n=90)                # one-off: builds and closes its own env
    summary = evaluate(PerishPilot().as_policy(env), env=env, n=90)   # pilots read env's live battle

The summary dict has the eval.csv metric columns (EVAL_FIELDS); wr_08, wr_09, wr_10 are the win rates
against the environment's held-out teams 08, 09, 10 (same column names for Env A and Env B).
"""

import numpy as np

from vgc import config, style_metrics
from vgc.env import make_env
from vgc.metrics import wilson

TEAM_COLUMNS = tuple(f"wr_{tid[1:]}" for tid in config.EVAL_TEAMS["A"])  # wr_08, wr_09, wr_10
assert TEAM_COLUMNS == tuple(f"wr_{tid[1:]}" for tid in config.EVAL_TEAMS["B"])
EVAL_FIELDS = ["eval_n", "wins", "losses", "ties", "win_rate", "wilson_low", "wilson_high", *TEAM_COLUMNS,
               "perish_use_rate", "perish_win_share", "seq_completion_rate", "mean_len_steps", "mean_len_turns",
               "fallback_rate", "truncated"]


def make_eval_env(env_name, seed=0, arm="eval", opponent=config.OPPONENT, reward="baseline"):
    """The evaluation env of a run: held-out teams, stratified, role "eval" accounts, no Monitor.
    The reward kind does not change evaluation (win/loss only); it is set for completeness."""
    return make_env(env_name, "eval", seed, role="eval", reward=reward, opponent=opponent, arm=arm, monitor=False)


def run_battles(policy_fn, env, n):
    """Play n battles with policy_fn on env; return the battle_end records."""
    records = []
    for _ in range(n):
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(policy_fn(obs, obs["action_mask"]))
            done = terminated or truncated
        records.append(info["battle_end"])
    return records


def evaluate(policy_fn, env_name=None, n=config.N_EVAL, stratified=True, env=None, opponent=config.OPPONENT,
             seed=0, arm="eval", return_battles=False):
    """Evaluate policy_fn for n battles on the held-out teams. Returns the summary dict (EVAL_FIELDS),
    plus "battles" (the per-battle records) if return_battles."""
    own_env = env is None
    if own_env:
        if env_name is None:
            raise ValueError("give env_name or env")
        env = (make_eval_env(env_name, seed, arm, opponent) if stratified else
               make_env(env_name, "train", seed, role="eval", opponent=opponent, arm=arm, monitor=False,
                        team_ids=config.EVAL_TEAMS[env_name]))
    try:
        teams = env.get_wrapper_attr("opp_teams")
        if stratified:
            if n % len(teams.team_ids):
                raise ValueError(f"n = {n} is not divisible by {len(teams.team_ids)} held-out teams")
            teams.restart(n // len(teams.team_ids))
        battles = run_battles(policy_fn, env, n)
    finally:
        if own_env:
            env.close()
    summary = summarise(battles, teams.team_ids, stratified)
    if return_battles:
        summary["battles"] = battles
    return summary


def summarise(battles, team_ids, stratified=True):
    n = len(battles)
    outcomes = np.array([b["outcome"] for b in battles])
    wins, losses = int((outcomes == 1).sum()), int((outcomes == -1).sum())
    by_team = {tid: [b["outcome"] == 1 for b in battles if b["opp_team"] == tid] for tid in team_ids}
    if stratified and len({len(v) for v in by_team.values()}) != 1:
        raise RuntimeError(f"evaluation not stratified: { {k: len(v) for k, v in by_team.items()} }")
    if set(b["opp_team"] for b in battles) - set(team_ids):
        raise RuntimeError("evaluation played a team outside the held-out list")
    lo, hi = wilson(wins, n)
    steps = sum(b["len_steps"] for b in battles)
    return dict(
        eval_n=n, wins=wins, losses=losses, ties=n - wins - losses, win_rate=wins / n, wilson_low=lo, wilson_high=hi,
        **{f"wr_{tid[1:]}": (float(np.mean(v)) if v else float("nan")) for tid, v in by_team.items()},
        perish_use_rate=style_metrics.perish_use_rate(battles),
        perish_win_share=style_metrics.perish_win_share(battles),
        seq_completion_rate=style_metrics.seq_completion_rate(battles),
        mean_len_steps=steps / n,
        mean_len_turns=float(np.mean([b["len_turns"] for b in battles])),
        fallback_rate=sum(b["fallback_count"] for b in battles) / steps,
        truncated=int(sum(b["truncated"] for b in battles)),
    )


def final_evaluation(policy_fn, env, n=config.N_FINAL_EVAL):
    """End-of-run evaluation: N_FINAL_EVAL battles (100 per held-out team)."""
    return evaluate(policy_fn, env=env, n=n)
