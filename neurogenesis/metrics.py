"""Measurement helpers: stability, activity statistics, timescales, statistics for contrasts."""
from __future__ import annotations

import math
import resource
import sys

import numpy as np


def all_finite(*arrays: np.ndarray) -> bool:
    return all(bool(np.all(np.isfinite(a))) for a in arrays)


def within(a: np.ndarray, lo: float, hi: float) -> bool:
    a = np.asarray(a)
    return bool(np.all((a >= lo) & (a <= hi)))


def fit_decay_tau(trace: np.ndarray, baseline: float, start: int, stop: int) -> float:
    """Fit y = A exp(-k/tau) to (trace - baseline) on [start, stop) by log-linear least squares."""
    y = np.asarray(trace[start:stop]) - baseline
    if np.any(y <= 0):
        y = np.abs(y)
    k = np.arange(len(y))
    good = y > 1e-300
    slope = np.polyfit(k[good], np.log(y[good]), 1)[0]
    return float(-1.0 / slope) if slope < 0 else math.inf


def recovery_time(trace: np.ndarray, target: float, start: int, tol: float = 0.01) -> float:
    """Steps after `start` until |trace - target| < tol and stays there to the end; inf if never."""
    dev = np.abs(np.asarray(trace[start:]) - target) >= tol
    if not dev.any():
        return 0.0
    last_bad = int(np.flatnonzero(dev)[-1])
    return float(last_bad + 1) if last_bad + 1 < len(dev) else math.inf


def activity_stats(rates: np.ndarray) -> dict:
    r = np.asarray(rates)
    return dict(mean=float(r.mean()), std=float(r.std()), min=float(r.min()), max=float(r.max()),
                frac_high=float(np.mean(r > 0.99)), frac_low=float(np.mean(r < 0.01)),
                finite=all_finite(r))


def trials_to_target(checkpoints: list[int], acc: list[float], target: float = 0.8) -> float:
    """First checkpoint with acc >= target that is sustained at the next checkpoint (or is last)."""
    for i, a in enumerate(acc):
        if a >= target and (i + 1 == len(acc) or acc[i + 1] >= target):
            return float(checkpoints[i])
    return math.inf


def peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024


def paired_bootstrap(diff: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> np.ndarray:
    d = np.asarray(diff, dtype=np.float64)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    return d[idx].mean(axis=1)


def holm_contrasts(diffs: dict[str, np.ndarray], thresholds: dict[str, float],
                   rng: np.random.Generator, alpha: float = 0.05, n_boot: int = 10000) -> dict:
    """Paired percentile bootstrap with Holm step-down. For the contrast ranked i (by bootstrap
    p-value) the CI level is 1 - alpha/(m - i). PASS needs mean >= threshold AND lower CI > 0
    (and all earlier-ranked contrasts rejected, per Holm)."""
    boots = {k: paired_bootstrap(v, rng, n_boot) for k, v in diffs.items()}
    pvals = {k: float(min(1.0, 2 * min(np.mean(b <= 0), np.mean(b >= 0)))) for k, b in boots.items()}
    order = sorted(diffs, key=lambda k: pvals[k])
    m, out, still = len(order), {}, True
    for i, k in enumerate(order):
        level = alpha / (m - i)
        lo, hi = np.quantile(boots[k], [level / 2, 1 - level / 2])
        mean = float(np.mean(diffs[k]))
        reject = still and lo > 0
        still = still and reject
        out[k] = dict(mean=mean, sd=float(np.std(diffs[k], ddof=1)) if len(diffs[k]) > 1 else 0.0,
                      ci_low=float(lo), ci_high=float(hi), ci_level=1 - level, p_boot=pvals[k],
                      holm_rank=i + 1, threshold=thresholds[k], holm_reject=bool(reject),
                      passed=bool(reject and mean >= thresholds[k]), n=len(diffs[k]))
    return out
