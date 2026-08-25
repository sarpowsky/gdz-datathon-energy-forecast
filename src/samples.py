"""Rolling-origin training-set construction.

THE central correctness rule of this project:
    a training row's features must be frozen at a cutoff STRICTLY BEFORE that
    row's date -- exactly as happens at test time.

Building features once at a single cutoff and then training on rows before that
cutoff leaks the target (a meter's own value feeds its own mean/month profile).
That leak scores near-perfectly in-sample and collapses on the real horizon.
So instead we emit several (cutoff -> next H days) blocks and stack them.
"""
import pandas as pd

from config import DATE, HORIZON_DAYS
import features as F


def rolling_cutoffs(start, end, step_days=30):
    return list(pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=f"{step_days}D"))


def build_training_frame(train, cutoffs, horizon=HORIZON_DAYS, max_target_date=None,
                         min_hist_days=90, verbose=True):
    """Stack one feature block per cutoff.

    max_target_date: hard wall so training targets never reach into the
    validation window (otherwise the fold is contaminated).
    """
    parts = []
    first = train[DATE].min()
    wall = pd.Timestamp(max_target_date) if max_target_date else None
    for cut in map(pd.Timestamp, cutoffs):
        if (cut - first).days < min_hist_days:
            continue
        end = cut + pd.Timedelta(days=horizon)
        if wall is not None:
            end = min(end, wall)
        if end <= cut:
            continue
        hist = train[train[DATE] <= cut]
        tgt = train[(train[DATE] > cut) & (train[DATE] <= end)]
        if hist.empty or tgt.empty:
            continue
        X = F.build(hist, tgt, cut)
        X = X.assign(cutoff=cut)
        parts.append(X)
        if verbose:
            print(f"  cutoff {cut.date()} -> {end.date()}: "
                  f"hist {len(hist):,}  rows {len(X):,}  cold {int(X.is_cold.sum()):,}")
    if not parts:
        raise ValueError("no cutoffs produced training rows")
    out = pd.concat(parts, ignore_index=True)
    # pd.concat flattens categoricals whose categories differ between blocks,
    # so recast the known set explicitly rather than sniffing dtypes.
    for c in F.CAT_COLS:
        if c in out.columns:
            out[c] = out[c].astype("string").astype("category")
    return out
