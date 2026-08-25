"""Fold construction.

The real task is: given everything up to 2026-03-31, predict 2026-04-01..07-31
(122 days, no intermediate actuals). A fold must reproduce all three of:
  (a) a 122-day blind horizon,
  (b) the Apr-Jul season,
  (c) >= 1 year of prior history (so per-meter month profiles exist).
No fold in this data satisfies all three -- see docs/MODELING-PLAN.md.
Use both folds below and treat their disagreement as the real error bar.
"""
import pandas as pd

from config import DATE, VALID_FOLDS


def make_folds(train, folds=None):
    folds = folds or VALID_FOLDS
    for name, cut, vs, ve in folds:
        cut, vs, ve = map(pd.Timestamp, (cut, vs, ve))
        hist = train[train[DATE] <= cut]
        valid = train[(train[DATE] >= vs) & (train[DATE] <= ve)]
        yield name, cut, hist, valid


def holdout_cold_meters(hist, valid, frac=0.25, seed=42):
    """Test is ~29% cold meters (2024/7036 unseen). A fold built by date alone
    under-represents that, so optionally hide a random slice of meters from
    history to simulate cold start honestly."""
    rng = pd.Series(sorted(valid["tanim"].unique())).sample(frac=frac, random_state=seed)
    hidden = set(rng)
    return hist[~hist["tanim"].isin(hidden)], hidden
