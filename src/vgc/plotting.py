"""Per-run learning-curve plot (runs/<run_id>/learning_curve.png), redrawn after every evaluation."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vgc import style_metrics  # noqa: E402
from vgc.metrics import auc  # noqa: E402

ROLLING = 200  # battles


def read_csv(path):
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 0 else pd.DataFrame()


def plot_run(run_dir):
    """learning_curve.png from eval.csv and train_episodes.csv: top = eval win rate (Wilson band) and eval
    Perish Song use; bottom = training battle length and training Perish Song use (rolling)."""
    ev = read_csv(run_dir / "eval.csv")
    if ev.empty:
        return
    episodes = read_csv(run_dir / "train_episodes.csv")
    steps = ev["step"].to_numpy(float)
    a = auc(steps, ev["win_rate"])
    disc = style_metrics.discovery_step(steps, ev["perish_use_rate"].to_numpy(float))
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(9, 6.5), height_ratios=[2, 1])
    top.fill_between(steps, ev["wilson_low"], ev["wilson_high"], alpha=0.25, color="tab:blue", label="Wilson 95%")
    top.plot(steps, ev["win_rate"], marker="o", ms=3, color="tab:blue", label="eval win rate (held-out teams)")
    top.plot(steps, ev["perish_use_rate"], marker="s", ms=3, ls="--", color="tab:purple",
             label="eval Perish Song use rate")
    if not np.isnan(disc):
        top.axvline(disc, color="tab:purple", lw=1, ls=":", label="discovery step")
    top.set_ylim(0, 1)
    top.set_ylabel("rate")
    disc_txt = "never" if np.isnan(disc) else f"{disc:,.0f}"
    top.set_title(f"{ev['run_id'].iloc[0]}   AUC {a:.3f}   discovery {disc_txt}", fontsize=10)
    top.legend(loc="lower right", fontsize=8)
    if len(episodes):
        roll = episodes["len_steps"].rolling(ROLLING, min_periods=1).mean()
        bottom.plot(episodes["step"], roll, color="tab:green")
        use_ax = bottom.twinx()
        use_ax.plot(episodes["step"], episodes["perish_song_used"].rolling(ROLLING, min_periods=1).mean(),
                    color="tab:purple", lw=1)
        use_ax.set_ylim(0, 1)
        use_ax.set_ylabel("train Perish use", color="tab:purple")
    bottom.set_ylabel(f"battle length (steps,\nrolling {ROLLING})", color="tab:green")
    bottom.set_xlabel("decision steps")
    fig.tight_layout()
    out = run_dir / "learning_curve.png"
    tmp = run_dir / "learning_curve.tmp.png"
    fig.savefig(tmp, dpi=110)
    plt.close(fig)
    os.replace(tmp, out)  # a viewer never sees a half-written PNG
