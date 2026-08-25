"""Competition metrics.

OFFICIAL METRIC: RMSLE (see docs/evaluation.md). Lower is better; negative
predictions are counted as 0. The others are kept because they are cheap to
compute and reveal *where* a model wins or loses -- but RMSLE is what scores.
"""
import numpy as np


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmsle(y, p):
    y = np.clip(np.asarray(y, float), 0, None)
    p = np.clip(np.asarray(p, float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2)))


def smape(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    den = (np.abs(y) + np.abs(p)) / 2.0
    out = np.where(den == 0, 0.0, np.abs(y - p) / np.where(den == 0, 1.0, den))
    return float(100 * np.mean(out))


def wmape(y, p):
    """Weighted MAPE = sum|y-p| / sum|y|. Robust to zeros, tail-dominated."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    s = np.sum(np.abs(y))
    return float(np.sum(np.abs(y - p)) / s) if s else float("nan")


REGISTRY = {"rmse": rmse, "mae": mae, "rmsle": rmsle, "smape": smape, "wmape": wmape}
# True == higher is better. All of ours are errors, so all False.
GREATER_IS_BETTER = {k: False for k in REGISTRY}


def score(y, p, metric):
    return REGISTRY[metric](y, p)


def report(y, p, prefix=""):
    """Print every metric -- useful while the official one is unconfirmed."""
    return {name: fn(y, p) for name, fn in REGISTRY.items()}
