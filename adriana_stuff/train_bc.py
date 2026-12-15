"""Step 2 of BC -> PPO: behaviour cloning. Train the PPO actor to copy the demonstrator.

    venv/bin/python -m adriana_stuff.train_bc --env A --seed 0
    venv/bin/python -m adriana_stuff.train_bc --env A --seed 0 --no-eval          # skip the BC-only evaluation

The network is exactly the one Aarush's PPO uses (aarush_stuff/policy.py TunablePolicy with the settings in
aarush_stuff/ppo.toml), so the weights load straight into PPO in step 3.

Loss: cross-entropy over masked logits. For one decision with teacher actions (a1, a2):
    loss = -log p(slot 1 = a1) - log p(slot 2 = a2 | slot 1 = a1)
which is exactly -log_prob from the policy's evaluate_actions (illegal actions have probability 0, slot 2 is
masked given slot 1). Only the actor gets gradients; the critic stays untrained (step 3 warms it up).

Splits whole battles (not single decisions) into train / validation, so validation is honest.

Writes to adriana_stuff/bc_models/:
    bc_<env>_s<seed>.pt        policy state_dict (actor trained, critic untouched)
    bc_<env>_s<seed>.csv       per epoch: train loss, validation loss, validation accuracy (both slots right)
    bc_<env>_s<seed>.json      settings + the "BC only" held-out evaluation (unless --no-eval)
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from vgc import config, net
from vgc.env import ACTION_SPACE, OBSERVATION_SPACE
from vgc.recorder import git_state, jsonable, seed_everything

from aarush_stuff import policy as ppo_policy
from aarush_stuff.ppo_settings import DEFAULT_PATH, load_settings
from adriana_stuff.record_demos import DEMO_DIR, demo_paths

LOCAL_ROOT = Path(__file__).resolve().parent
BC_DIR = LOCAL_ROOT / "bc_models"


def bc_paths(env_name, seed, bc_dir=BC_DIR):
    stem = bc_dir / f"bc_{env_name}_s{seed}"
    return stem.with_suffix(".pt"), stem.with_suffix(".csv"), stem.with_suffix(".json")


def model_settings(config_path=DEFAULT_PATH, variants=()):
    """Model dimensions from Aarush's PPO config, so BC and PPO build the same network."""
    cells = len(config.EVAL_TEAMS["A"]) * len(config.EVAL_OPPONENTS)
    return load_settings(config_path, "main", list(variants), cells)


def build_policy(settings, lr):
    """The same actor-critic PPO builds (PPO._setup_model calls the policy class like this)."""
    return ppo_policy.TunablePolicy(OBSERVATION_SPACE, ACTION_SPACE, lambda _: lr,
                                    **ppo_policy.ppo_policy_kwargs(settings["model"]))


def load_demos(env_name, demo_dir=DEMO_DIR):
    npz_path, _ = demo_paths(env_name, demo_dir)
    data = np.load(npz_path)
    return {k: data[k] for k in data.files}


def batch_tensors(data, idx, device):
    obs = {"observation": torch.as_tensor(data["observation"][idx], device=device).float(),
           "action_mask": torch.as_tensor(data["action_mask"][idx], device=device).float()}
    act = torch.as_tensor(data["action"][idx], device=device).long()
    return obs, act


def bc_loss(policy, obs, act):
    """Mean negative log-likelihood of the teacher's joint actions (masked, slot 2 given slot 1)."""
    _, log_prob, _ = policy.evaluate_actions(obs, act)
    return -log_prob.mean()


@torch.no_grad()
def evaluate_split(policy, data, idx, device, batch_size):
    policy.set_training_mode(False)
    total, correct = 0.0, 0
    for start in range(0, len(idx), batch_size):
        obs, act = batch_tensors(data, idx[start:start + batch_size], device)
        total += bc_loss(policy, obs, act).item() * len(act)
        greedy, _, _ = policy.forward(obs, deterministic=True)
        correct += (greedy.reshape(-1, 2) == act).all(dim=1).sum().item()
    return total / len(idx), correct / len(idx)


def train(policy, data, train_idx, val_idx, epochs, batch_size, lr, device, rng, log=print):
    actor_params = [p for name, p in policy.named_parameters() if not name.startswith(("vf_", "value_net",
                                                                                        "mlp_extractor.value"))]
    optimizer = torch.optim.Adam(actor_params, lr=lr)
    policy.actor_grad = True
    rows = []
    val_loss, val_acc = evaluate_split(policy, data, val_idx, device, batch_size)
    rows.append(dict(epoch=0, train_loss=None, val_loss=val_loss, val_accuracy=val_acc))
    log(f"[bc] epoch 0: val loss {val_loss:.3f}, val accuracy {val_acc:.3f}")
    for epoch in range(1, epochs + 1):
        policy.set_training_mode(True)
        order = rng.permutation(train_idx)
        total = 0.0
        for start in range(0, len(order), batch_size):
            obs, act = batch_tensors(data, order[start:start + batch_size], device)
            loss = bc_loss(policy, obs, act)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 0.5)
            optimizer.step()
            total += loss.item() * len(act)
        val_loss, val_acc = evaluate_split(policy, data, val_idx, device, batch_size)
        rows.append(dict(epoch=epoch, train_loss=total / len(order), val_loss=val_loss, val_accuracy=val_acc))
        log(f"[bc] epoch {epoch}: train loss {total / len(order):.3f}, val loss {val_loss:.3f}, "
            f"val accuracy {val_acc:.3f}")
    policy.set_training_mode(False)
    return rows


def split_battles(battle, val_frac, rng):
    battles = np.unique(battle)
    n_val = max(1, int(round(val_frac * len(battles))))
    val_battles = rng.choice(battles, size=n_val, replace=False)
    is_val = np.isin(battle, val_battles)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", required=True, choices=config.ENVS)
    parser.add_argument("--seed", required=True, type=int, choices=config.SEEDS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--config", type=Path, default=DEFAULT_PATH, help="Aarush's PPO TOML (model size)")
    parser.add_argument("--variant", action="append", default=[], help="same --variant flags as the PPO runs")
    parser.add_argument("--demo-dir", type=Path, default=DEMO_DIR)
    parser.add_argument("--no-eval", action="store_true", help="skip the BC-only held-out evaluation")
    parser.add_argument("--n-eval", type=int, default=config.N_FINAL_EVAL)
    args = parser.parse_args()
    pt_path, csv_path, json_path = bc_paths(args.env, args.seed)
    if pt_path.exists():
        parser.error(f"{pt_path} exists; delete it first if you really want to retrain")
    BC_DIR.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cpu")
    settings = model_settings(args.config, args.variant)
    data = load_demos(args.env, args.demo_dir)
    train_idx, val_idx = split_battles(data["battle"], args.val_frac, rng)
    print(f"[bc] env {args.env} seed {args.seed}: {len(train_idx)} train / {len(val_idx)} validation decisions")

    policy = build_policy(settings, args.lr).to(device)
    start = time.time()
    rows = train(policy, data, train_idx, val_idx, args.epochs, args.batch_size, args.lr, device, rng)
    torch.save(policy.state_dict(), pt_path)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(env=args.env, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                   val_frac=args.val_frac, model=settings["model"], variants=args.variant,
                   train_decisions=len(train_idx), val_decisions=len(val_idx), final=rows[-1],
                   train_seconds=time.time() - start, git=git_state())
    print(f"[bc] saved {pt_path} ({summary['train_seconds']:.0f} s)")

    if not args.no_eval:
        # "BC only": the cloned policy before any RL, on the same held-out evaluation as every arm.
        from vgc.evaluate import evaluate, make_eval_env
        eval_env = make_eval_env(args.env, seed=args.seed, arm="bcev")
        try:
            result = evaluate(net.policy_fn(policy), env=eval_env, n=args.n_eval)
        finally:
            eval_env.close()
        summary["heldout_eval"] = result
        print(f"[bc] BC-only held-out win rate {result['win_rate']:.3f} "
              f"[{result['wilson_low']:.3f}, {result['wilson_high']:.3f}], perish use {result['perish_use_rate']:.2f}")
    json_path.write_text(json.dumps(jsonable(summary), indent=2))


if __name__ == "__main__":
    main()
