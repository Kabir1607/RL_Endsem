"""Summary statistics shared by evaluation, H1 and analysis (ported from the midsem)."""

import math

import numpy as np

from vgc import config


def wilson(wins, n, z=config.WILSON_Z):
    """Wilson 95% interval (low, high) for wins out of n; (nan, nan) for n = 0."""
    if n == 0:
        return float("nan"), float("nan")
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def auc(steps, win_rates):
    """Trapezoidal area under (step, win_rate) divided by the last step (average win rate so far)."""
    steps, win_rates = np.asarray(steps, float), np.asarray(win_rates, float)
    if len(steps) < 2 or steps[-1] <= steps[0]:
        return float("nan")
    return float(np.trapezoid(win_rates, steps) / (steps[-1] - steps[0]))


def first_sustained_step(steps, values, threshold, consecutive=config.DISCOVERY_CONSECUTIVE):
    """First step at which values >= threshold for `consecutive` evaluations in a row; NaN if never."""
    run = 0
    for i, v in enumerate(values):
        run = run + 1 if v >= threshold else 0
        if run == consecutive:
            return float(steps[i - consecutive + 1])
    return float("nan")
