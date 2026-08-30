"""Mechanical leakage tests for the external-data features.

Run before every submission:  .venv/bin/python src/check_leakage.py

Background: an earlier iteration of this pipeline built features at a cutoff
LATER than the rows they described and scored RMSLE 2.19 against a naive
baseline of 1.04 -- while looking excellent in training. Adding weather and
calendar covariates widens the surface for that class of mistake, so the
guarantees are asserted rather than argued.

Four tests, in order of what they rule out:

  1. FUTURE-BLINDNESS  Corrupt every target value after the cutoff, rebuild the
     design matrix, and require it to come out bit-identical. This is the
     strong one: it proves no post-cutoff `tuketim` reaches any feature,
     including the new m_cdd_beta / g_*_beta weather-response coefficients.

  2. EXOGENEITY  The w_* and c_* columns must be identical no matter what
     history is supplied, because they are functions of (district, date) alone.
     This is what licenses joining them directly onto horizon rows.

  3. GUARDS  features.build() must refuse a hist that reaches past the cutoff,
     and a frame that starts at or before it.

  4. ROLLING ORIGINS  Every row samples.build_training_frame emits must be
     dated strictly after the cutoff it was built at, and no target may fall
     inside the validation window.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import data as D
import features as F
import weather as W
from config import DATE, HORIZON_DAYS, TARGET, VALID_FOLDS
from samples import build_training_frame, rolling_cutoffs

OK, FAIL = "  PASS", "  FAIL"
_failures = []


def check(name, cond, detail=""):
    print(f"{OK if cond else FAIL}  {name}{(' -- ' + detail) if detail else ''}")
    if not cond:
        _failures.append(name)
    return cond


# Columns that never enter the model but DO enter a prediction, via the
# post-processing in train.py. They are target-derived, so they are subject to
# the same cutoff rule as any feature and must be tested here -- being in
# features.DROP keeps them out of the matrix, not out of the submission.
POSTPROC_COLS = ["g_nested_active"]


def _matrix(hist, frame, cutoff):
    X = F.build(hist, frame, cutoff)
    cols = [c for c in F.feature_columns(X) if c not in F.CAT_COLS]
    cols += [c for c in POSTPROC_COLS if c in X.columns and c not in cols]
    return X.sort_values([F.ID, DATE]).reset_index(drop=True)[cols]


def test_future_blindness(tr, cutoff):
    """Corrupting post-cutoff targets must not move a single feature value."""
    hist = tr[tr[DATE] <= cutoff]
    frame = tr[(tr[DATE] > cutoff) & (tr[DATE] <= cutoff + pd.Timedelta(days=HORIZON_DAYS))]

    poisoned = tr.copy()
    fut = poisoned[DATE] > cutoff
    rng = np.random.default_rng(0)
    poisoned.loc[fut, TARGET] = rng.uniform(0, 1e7, size=int(fut.sum()))
    p_hist = poisoned[poisoned[DATE] <= cutoff]
    p_frame = poisoned[(poisoned[DATE] > cutoff)
                       & (poisoned[DATE] <= cutoff + pd.Timedelta(days=HORIZON_DAYS))]

    A, B = _matrix(hist, frame, cutoff), _matrix(p_hist, p_frame, cutoff)
    check("same columns", list(A.columns) == list(B.columns))
    same = A.equals(B)
    if not same:
        diff = [c for c in A.columns
                if not A[c].equals(B[c])
                and not np.allclose(A[c].to_numpy(dtype="float64"),
                                    B[c].to_numpy(dtype="float64"),
                                    rtol=0, atol=0, equal_nan=True)]
        check("no feature responds to future targets", not diff,
              f"contaminated: {diff[:8]}")
    else:
        check("no feature responds to future targets", True,
              f"{A.shape[1]} numeric features, {len(A):,} rows identical")


def test_exogeneity(tr, cutoff):
    """w_* and c_* must not depend on the history they were built alongside."""
    frame = tr[(tr[DATE] > cutoff) & (tr[DATE] <= cutoff + pd.Timedelta(days=HORIZON_DAYS))]
    full = tr[tr[DATE] <= cutoff]
    thin = full[full[DATE] > cutoff - pd.Timedelta(days=100)]     # much less history

    A = F.build(full, frame, cutoff).sort_values([F.ID, DATE]).reset_index(drop=True)
    B = F.build(thin, frame, cutoff).sort_values([F.ID, DATE]).reset_index(drop=True)

    exo = [c for c in A.columns if c.startswith(("w_", "c_"))]
    bad = [c for c in exo if not A[c].equals(B[c])]
    check("w_*/c_* invariant to history", not bad, f"{len(exo)} columns; drifted: {bad[:8]}")

    # ... and the target-derived ones SHOULD move, otherwise they are inert.
    endo = [c for c in A.columns if c.startswith("m_lt_")]
    moved = [c for c in endo if not A[c].equals(B[c])]
    check("m_* respond to history", len(moved) > 0,
          f"{len(moved)}/{len(endo)} changed when history was cut")


def test_guards(tr, cutoff):
    frame = tr[(tr[DATE] > cutoff) & (tr[DATE] <= cutoff + pd.Timedelta(days=HORIZON_DAYS))]
    bad_hist = tr[tr[DATE] <= cutoff + pd.Timedelta(days=30)]
    try:
        F.build(bad_hist, frame, cutoff)
        check("build() rejects hist past cutoff", False, "no error raised")
    except ValueError:
        check("build() rejects hist past cutoff", True)

    hist = tr[tr[DATE] <= cutoff]
    bad_frame = tr[tr[DATE] <= cutoff + pd.Timedelta(days=30)]
    try:
        F.build(hist, bad_frame, cutoff)
        check("build() rejects frame at/before cutoff", False, "no error raised")
    except ValueError:
        check("build() rejects frame at/before cutoff", True)


def test_rolling_origins(tr):
    """Every training row must post-date its own cutoff and stop at the wall."""
    name, cut, vs, ve = VALID_FOLDS[0]
    cut = pd.Timestamp(cut)
    cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=120),
                           cut - pd.Timedelta(days=1), 30)
    X = build_training_frame(tr, cuts, horizon=HORIZON_DAYS, max_target_date=cut,
                             min_hist_days=120, verbose=False)
    check("every row post-dates its cutoff", bool((X[DATE] > X["cutoff"]).all()),
          f"{len(X):,} rows across {X['cutoff'].nunique()} origins")
    check(f"no target reaches the {name} window",
          bool((X[DATE] <= cut).all()),
          f"max target date {X[DATE].max().date()} <= cutoff {cut.date()}")
    span = (X[DATE] - X["cutoff"]).dt.days
    check("horizon respected", bool(span.between(1, HORIZON_DAYS).all()),
          f"days-ahead range {span.min()}..{span.max()}")


def test_row_existence_is_not_a_target(tr, cutoff):
    """The boundary correction reads WHICH (tanim, tarih) rows exist, not what
    they contain. That is an input -- test.csv hands us the row set -- so it is
    outside the cutoff rule, which governs target-derived features. Assert the
    distinction mechanically rather than arguing it: corrupt every post-cutoff
    target and require the shift vector to come out identical.
    """
    import train as T
    hist = tr[tr[DATE] <= cutoff]
    frame = tr[(tr[DATE] > cutoff) & (tr[DATE] <= cutoff + pd.Timedelta(days=HORIZON_DAYS))]
    a = T.boundary_shift(frame, hist)

    poisoned = frame.copy()
    rng = np.random.default_rng(0)
    poisoned[TARGET] = rng.uniform(0, 1e7, size=len(poisoned))
    b = T.boundary_shift(poisoned, hist)
    check("boundary shift ignores target values", np.array_equal(a, b),
          f"{int((a != 0).sum()):,} of {len(a):,} rows shifted")
    # ...and it must never fire on a row whose meter is merely censored by the
    # frame edge, which is what separates a real partial read from an artefact.
    last = frame[DATE].max()
    on_edge = (frame[DATE] == last).to_numpy()
    interior_end = a[on_edge] == T.BOUNDARY_SHIFT["end"]
    check("no shift on frame-edge (censored) rows", not interior_end.any(),
          f"{int(on_edge.sum()):,} rows on {last.date()}")


def test_weather_coverage(tr):
    """A silent NaN join would quietly disable every weather feature."""
    wx = W.load()
    te = D.load_test()
    need_d = set(tr["ilce"]) | set(te["ilce"])
    check("weather covers every district", not (need_d - set(wx["ilce"])),
          f"{len(set(wx['ilce']))} districts")
    span = pd.date_range(tr[DATE].min(), te[DATE].max(), freq="D")
    have = set(wx[DATE].unique())
    missing = [d for d in span if d not in have]
    check("weather covers every date train..test", not missing,
          f"{span.min().date()} -> {span.max().date()}, {len(missing)} gaps")


def subsample(tr, n_meters, seed=0):
    """Restrict to n random meters, keeping every row for those meters.

    The properties under test are per-row, so a meter subsample tests exactly
    the same guarantees on a frame small enough to run inside a notebook.
    """
    keep = (pd.Series(sorted(tr[F.ID].unique()))
            .sample(n=min(n_meters, tr[F.ID].nunique()), random_state=seed))
    return tr[tr[F.ID].isin(set(keep))].reset_index(drop=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Leakage checks. See module docstring.")
    ap.add_argument("--fast", action="store_true",
                    help="subsample meters and skip the rolling-origin build "
                         "(~10s instead of ~10min) -- for notebooks and quick loops")
    ap.add_argument("--meters", type=int, default=None,
                    help="explicit meter subsample size")
    a = ap.parse_args()

    tr = D.load_train()
    full = tr
    n = a.meters or (400 if a.fast else None)
    if n:
        tr = subsample(tr, n)
        print(f"SUBSAMPLED to {tr[F.ID].nunique():,} meters / {len(tr):,} rows "
              f"(of {full[F.ID].nunique():,} / {len(full):,})")

    cutoff = pd.Timestamp(VALID_FOLDS[0][1])
    print(f"Leakage checks at cutoff {cutoff.date()}  (train {len(tr):,} rows)\n")

    print("1. future-blindness")
    test_future_blindness(tr, cutoff)
    print("\n2. exogeneity of external data")
    test_exogeneity(tr, cutoff)
    print("\n3. runtime guards")
    test_guards(tr, cutoff)
    if a.fast:
        print("\n4. rolling origins -- SKIPPED (--fast); run without --fast before submitting")
    else:
        print("\n4. rolling origins")
        test_rolling_origins(tr)
    print("\n5. external-data coverage")
    test_weather_coverage(full)
    print("\n6. row existence is an input, not a label")
    test_row_existence_is_not_a_target(tr, cutoff)

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} check(s): {_failures}")
        sys.exit(1)
    print("All leakage checks passed.")
