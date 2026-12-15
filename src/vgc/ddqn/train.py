"""Train one Double DQN run (uniform replay, or prioritised with --per) through the shared pipeline.

    python -m vgc.ddqn.train --env A --seed 0                    # main run, uniform replay
    python -m vgc.ddqn.train --env A --seed 0 --per              # main run, prioritised replay
    python -m vgc.ddqn.train --env A --seed 0 --profile smoke    # 2k-step pipeline check (suffix "smoke")
    python -m vgc.ddqn.train --env A --seed 0 --profile sanity   # context.md 8.3: 50k steps

Outputs runs/<ddqn|ddqnper>_<env>_baseline_s<seed>[_<suffix>]/ in the common run format (RunRecorder),
plus q_returns.csv (Q at a battle's first decision vs its realised discounted return) and diagnostics.csv
(loss, Q, epsilon, beta, buffer and sampled Perish shares, steps/s). Reward: baseline (H6 is PPO-only).
"""

import argparse
import csv
import time

import numpy as np
import torch

from vgc import config, net
from vgc.ddqn.agent import DDQNAgent, DDQNSettings, select_actions
from vgc.ddqn.policy import save_checkpoint
from vgc.ddqn.replay import PrioritizedReplay, UniformReplay
from vgc.env import make_env
from vgc.recorder import RunRecorder, seed_everything

Q_RETURN_FIELDS = ["step", "battle_idx", "opp_team", "opponent", "start_max_q", "discounted_return", "terminated"]


def make_replay(settings, seed):
    rng = np.random.default_rng([seed, 1])  # replay sampling stream, separate from exploration
    kwargs = dict(n_step=settings.n_step, gamma=settings.gamma, rng=rng, obs_dtype=settings.obs_dtype)
    if settings.per:
        return PrioritizedReplay(settings.capacity, alpha=settings.per_alpha, eps=settings.per_eps, **kwargs)
    return UniformReplay(settings.capacity, **kwargs)


def run(env, recorder, agent, replay, settings, q_file, verbose=True):
    """The decision loop. The caller owns and closes env, recorder and q_file."""
    s = settings
    if s.capacity < s.total_steps:
        raise ValueError("replay capacity must cover the step budget (nothing is overwritten)")
    if s.total_steps % s.eval_freq:
        raise ValueError("total_steps must be a multiple of eval_freq")
    masks = env.get_wrapper_attr("action_masks")
    q_writer = csv.DictWriter(q_file, Q_RETURN_FIELDS)
    q_writer.writeheader()
    meta = dict(settings=s.hyperparameters(), run_id=recorder.run_id)
    step = 0

    def save(path):
        save_checkpoint(path, agent, step, meta)

    def evaluate():
        row = recorder.evaluate(step, agent.greedy, save)
        if verbose:
            print(f"[eval] step {step:,}: win {row['win_rate']:.3f} [{row['wilson_low']:.3f}, "
                  f"{row['wilson_high']:.3f}] perish use {row['perish_use_rate']:.2f}", flush=True)

    evaluate()  # the untrained policy is the first point of the curve
    obs, _ = env.reset()
    first, ep_len, disc_return, start_q = True, 0, 0.0, 0.0
    last, sampled_perish, t_log = {}, [], time.time()
    for step in range(1, s.total_steps + 1):
        x = np.array(obs["observation"], dtype=np.float32, copy=True)
        mask = np.array(masks(), dtype=bool, copy=True)
        eps = s.epsilon(step - 1)
        q = agent.q_values(x, mask)
        if first:  # (1/D) sum_d max_legal Q_d at the battle's first decision, as in the target
            start_q = float(np.mean([q[d][legal].max() for d, legal in enumerate(mask.reshape(2, -1))]))
            first = False
        a = select_actions(q, mask, eps, agent.rng)
        obs, reward, terminated, truncated, info = env.step(a)
        next_mask = masks()
        replay.add(x, mask, info["executed_action"], reward, obs["observation"], next_mask,
                   terminated, truncated, perish=info["perish_related"])
        disc_return += s.gamma ** ep_len * reward
        ep_len += 1

        if step > s.learning_starts and step % s.train_freq == 0 and len(replay) >= s.batch_size:
            batch = replay.sample(s.batch_size, beta=s.beta(step))
            last, td_abs = agent.update(batch)
            replay.update_priorities(batch["idx"], td_abs)
            sampled_perish.append(float(batch["perish"].mean()))

        if terminated or truncated:
            end = info["battle_end"]
            recorder.episode_end(step, end)
            q_writer.writerow(dict(step=step, battle_idx=recorder.battles, opp_team=end["opp_team"],
                                   opponent=end["opponent"], start_max_q=start_q, discounted_return=disc_return,
                                   terminated=terminated))
            q_file.flush()
            first, ep_len, disc_return = True, 0, 0.0
            if step < s.total_steps:
                obs, _ = env.reset()

        if step % s.log_freq == 0:
            now = time.time()
            recorder.log_scalars(step, {**last, "epsilon": eps, "beta": s.beta(step) if s.per else None,
                                        "replay_size": len(replay), "updates": agent.updates,
                                        "perish_share_buffer": replay.perish_share(),
                                        "perish_share_sampled": float(np.mean(sampled_perish)) if sampled_perish
                                        else None,
                                        "max_priority": getattr(replay, "max_priority", None),
                                        "steps_per_s": s.log_freq / (now - t_log)})
            sampled_perish, t_log = [], now
        if step % s.eval_freq == 0:
            evaluate()
    row = recorder.final(step, agent.greedy, s.n_final)
    if verbose:
        print(f"[final] step {step:,}: win {row['win_rate']:.3f} [{row['wilson_low']:.3f}, "
              f"{row['wilson_high']:.3f}] n={row['eval_n']}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, choices=config.ENVS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--per", action="store_true", help="prioritised replay (arm ddqnper)")
    ap.add_argument("--profile", default="main", choices=("main", "smoke", "sanity"))
    ap.add_argument("--device", default=config.DEVICE)
    ap.add_argument("--suffix", default=None, help="default: the profile name unless main")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    settings = DDQNSettings.for_profile(args.profile, per=args.per)
    arm = "ddqnper" if args.per else "ddqn"
    suffix = args.suffix if args.suffix is not None else ("" if args.profile == "main" else args.profile)
    if args.profile == "main" and args.seed not in config.DDQN_SEEDS:
        raise ValueError(f"seed {args.seed} is not in config.DDQN_SEEDS")
    seed_everything(args.seed)
    device = net.device(args.device)
    env = make_env(args.env, "train", args.seed, reward="baseline", arm="dper" if args.per else "ddqn")
    recorder = RunRecorder(arm, args.env, "baseline", args.seed, suffix=suffix, overwrite=args.overwrite,
                           n_eval=settings.n_eval)
    agent = DDQNAgent(settings, device, np.random.default_rng([args.seed, 0]))
    replay = make_replay(settings, args.seed)
    recorder.write_run_config(settings.hyperparameters(), train_env=env,
                              extra=dict(device=str(device), torch_threads=torch.get_num_threads()))
    print(f"{recorder.run_id}: {settings.total_steps:,} steps on {device}, replay "
          f"{type(replay).__name__} ({replay.obs.nbytes / 2**30:.2f} GiB observations)", flush=True)
    try:
        with open(recorder.dir / "q_returns.csv", "w", newline="") as q_file:
            run(env, recorder, agent, replay, settings, q_file)
    finally:
        recorder.close()
        env.close()


if __name__ == "__main__":
    main()
