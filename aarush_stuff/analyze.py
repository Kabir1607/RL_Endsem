"""Aggregate completed Perish study runs and plot every seed.

    PYTHONPATH=src python -m aarush_stuff.analyze
    PYTHONPATH=src python -m aarush_stuff.analyze --profile pilot
    PYTHONPATH=src python -m aarush_stuff.analyze --profile smoke
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from vgc import config, metrics, style_metrics
from aarush_stuff.ppo_settings import LOCAL_ROOT

matplotlib.use("Agg")
from matplotlib import pyplot as plt


LABELS = {
    ("ppo", "baseline"): "PPO",
    ("ppo", "perish"): "PPO + perish-aware",
}
CURVES = {
    "win_rate": "Win rate",
    "perish_use_rate": "Perish Song use rate",
    "policy_entropy": "Policy entropy (nats)",
    "perish_song_probability": "Perish Song probability when legal",
}


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_runs(root, include_non_main, profile_filter=None):
    runs = []
    for path in sorted(root.glob("*/run_config.json")):
        meta = json.loads(path.read_text())
        extra = meta.get("extra", {})
        hyper = meta.get("hyperparameters", {})
        profile = extra.get("profile", hyper.get("profile"))
        if profile is None:
            base = config.run_id(meta["arm"], meta["env"], meta["reward"], meta["seed"])
            profile = "main" if meta["run_id"] == base else "other"
        if profile_filter is not None and profile != profile_filter:
            continue
        if profile_filter is None and profile != "main" and not include_non_main:
            continue
        expected = extra.get("total_steps", hyper.get("total_steps", meta["config"]["TOTAL_STEPS"]))
        final = read_rows(path.parent / "final_eval.csv")
        if not final or int(final[-1]["step"]) != expected:
            continue
        evaluation = sorted(read_rows(path.parent / "eval.csv"), key=lambda row: int(row["step"]))
        if not evaluation or int(evaluation[-1]["step"]) != expected:
            continue
        default_label = meta["arm"] if meta["reward"] == "baseline" else f'{meta["arm"]} ({meta["reward"]})'
        label = LABELS.get((meta["arm"], meta["reward"]), default_label)
        if extra.get("variants"):
            label += " · " + " + ".join(extra["variants"])
        if profile != "main":
            label += f" ({profile})"
        runs.append((label, final[-1], evaluation, read_rows(path.parent / "diagnostics.csv")))
    return runs


def plot_curves(runs, labels, path, wall_time=False):
    curves = {"win_rate": CURVES["win_rate"]} if wall_time else CURVES
    fig, axes = plt.subplots(len(curves), len(config.ENVS), figsize=(12, 4 if wall_time else 10),
                             sharex="col", squeeze=False)
    colors = dict(zip(labels, plt.cm.tab20(np.linspace(0, 1, len(labels)))))
    for col, env in enumerate(config.ENVS):
        axes[0, col].set_title(f"Environment {env}")
    for label, final, evaluation, diagnostics in runs:
        col = config.ENVS.index(final["env"])
        for row, (key, title) in enumerate(curves.items()):
            ax = axes[row, col]
            if key in evaluation[0]:
                points = [(float(r["wall_time_s"]) / 60 if wall_time else int(r["step"]), float(r[key]))
                          for r in evaluation]
            else:
                points = sorted((int(r["step"]), float(r["value"])) for r in diagnostics
                                if r["key"] == key and r["value"])
            if points:
                ax.plot(*zip(*points), color=colors[label], alpha=0.75, marker=".",
                        label=f'{label}, seed {final["seed"]}')
            if col == 0:
                ax.set_ylabel(title)
            ax.grid(alpha=0.2)
    for col in range(len(config.ENVS)):
        handles, names = axes[0, col].get_legend_handles_labels()
        if handles:
            axes[0, col].legend(handles, names, fontsize=8)
        axes[-1, col].set_xlabel("Elapsed minutes (including evaluation)" if wall_time else "Training decision steps")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_style(runs, labels, path):
    scores = np.full((len(config.ENVS), len(labels)), np.nan)
    counts = np.zeros_like(scores, dtype=int)
    for row, env in enumerate(config.ENVS):
        for col, label in enumerate(labels):
            values = [float(final["perish_win_share"]) for arm, final, _, _ in runs
                      if arm == label and final["env"] == env]
            defined = [value for value in values if np.isfinite(value)]
            if defined:
                scores[row, col] = np.mean(defined)
                counts[row, col] = len(defined)
    fig, ax = plt.subplots(figsize=(max(6, 2 * len(labels)), 3))
    palette = plt.cm.Blues.copy()
    palette.set_bad("#e5e7eb")
    heatmap = ax.imshow(scores, vmin=0, vmax=1, cmap=palette, aspect="auto")
    ax.set_xticks(range(len(labels)), labels, rotation=15, ha="right")
    ax.set_yticks(range(len(config.ENVS)), [f"Env {env}" for env in config.ENVS])
    for (row, col), score in np.ndenumerate(scores):
        text = f"{score:.1%}\n{counts[row, col]} seed(s)" if np.isfinite(score) else "—"
        ax.text(col, row, text, ha="center", va="center", color="white" if score > 0.55 else "black")
    fig.colorbar(heatmap, ax=ax, label="Perish-win share (mean over seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=LOCAL_ROOT / "runs")
    parser.add_argument("--output-dir", type=Path, default=LOCAL_ROOT / "figures" / "analysis")
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--include-non-main", action="store_true")
    profiles.add_argument("--profile", choices=("main", "smoke", "pilot", "sanity"))
    args = parser.parse_args()
    runs = load_runs(args.runs_dir, args.include_non_main, args.profile)
    if not runs:
        parser.error(f"no completed matching runs in {args.runs_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run_summary.csv").open("w", newline="") as handle:
        fields = list(dict.fromkeys(key for _, final, _, _ in runs for key in final))
        fields += ["variant_label", "win_rate_auc", "discovery_step"]
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for label, final, evaluation, _ in runs:
            steps = [int(r["step"]) for r in evaluation]
            discovery = style_metrics.discovery_step(steps, [float(r["perish_use_rate"]) for r in evaluation])
            writer.writerow(dict(final, variant_label=label,
                                 win_rate_auc=metrics.auc(steps, [float(r["win_rate"]) for r in evaluation]),
                                 discovery_step=int(discovery) if np.isfinite(discovery) else "never"))
    labels = sorted({label for label, _, _, _ in runs})
    plot_curves(runs, labels, args.output_dir / "learning_curves.png")
    plot_curves(runs, labels, args.output_dir / "win_rate_wall_time.png", wall_time=True)
    plot_style(runs, labels, args.output_dir / "style_heatmap.png")


if __name__ == "__main__":
    main()
