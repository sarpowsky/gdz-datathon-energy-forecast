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
    """Test is ~29% cold meters (2024/7036 unseen), but a date-based fold only
    reaches ~14% of validation rows. Hiding a random meter slice from history
    restores a test-like cold share.

    Caveat: this only makes the meters cold in the VALIDATION features -- they
    still appear in the rolling training blocks, which are built from the full
    train frame. So it is a diagnostic for cold-row error, not a fully faithful
    simulation. Read the `cold` line of the fold report, not the headline.
    """
    rng = pd.Series(sorted(valid["tanim"].unique())).sample(frac=frac, random_state=seed)
    hidden = set(rng)
    return hist[~hist["tanim"].isin(hidden)], hidden
