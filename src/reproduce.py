"""Reproduce the final submission (private RMSLE 1.03576) from the command line.

The steps are the ones notebooks/kaggle/01-submission.ipynb runs on Kaggle, in
the same order, and both take their constants from src/recipe.py.

  .venv/bin/python src/check_leakage.py            # the gate the notebook runs first
  .venv/bin/python src/reproduce.py                # -> submissions/sub_final.csv

The full fit takes ~35-45 min on 16 cores (5 seeds x 3000 rounds). Plan for
**~10 GB of free memory**: the training frame is ~4.4 GB, and both the stack
that builds it and LightGBM's float64 copy of it hold roughly twice that for a
moment. On a 16 GB machine with a browser and an editor open it gets
OOM-killed, so close them or run it somewhere larger; Kaggle's kernels have
30 GB. Do not run another heavy job next to it.

  --digest PATH    also write a fingerprint of the design matrices, taken
                   before training. analysis/run_nb.py writes the same one for
                   the notebook, so the two paths can be compared bit for bit.
  --frames-only    stop after the matrices (and the digest); no training.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_submission
import config as C
import data as D
import features as F
import recipe as R
import season_check
import train as T
from samples import build_training_frame, rolling_cutoffs


def matrix_digest(X, cols):
    """sha256 of each column's exact contents, in order.

    Plain numpy columns are hashed as raw bytes, so -0.0 vs 0.0 or a different
    NaN payload counts as a difference. Categoricals are hashed as codes plus
    their category labels; anything else goes through pandas' own row hash.
    """
    out = {}
    for c in cols:
        s = X[c]
        h = hashlib.sha256(str(s.dtype).encode())
        if isinstance(s.dtype, pd.CategoricalDtype):
            h.update(np.ascontiguousarray(s.cat.codes.to_numpy()).tobytes())
            h.update("\x1f".join(map(str, s.cat.categories)).encode())
        elif isinstance(s.dtype, np.dtype) and s.dtype != object:
            h.update(np.ascontiguousarray(s.to_numpy()).tobytes())
        else:
            h.update(pd.util.hash_pandas_object(s, index=False).to_numpy().tobytes())
        out[c] = h.hexdigest()
    return out


def frames_digest(Xtr, Xte, cols):
    """What the model is trained on and predicts from: the feature columns,
    the target, and the submission ids, each in row order."""
    return {"cols": list(cols),
            "train_shape": [len(Xtr), len(cols)],
            "test_shape": [len(Xte), len(cols)],
            "train": matrix_digest(Xtr, list(cols) + [C.TARGET]),
            "test": matrix_digest(Xte, list(cols) + ["id"])}


def build_frames(tr, te):
    cut = pd.Timestamp(C.TRAIN_END)
    cuts = rolling_cutoffs(tr[C.DATE].min() + pd.Timedelta(days=R.MIN_HIST_DAYS),
                           cut - pd.Timedelta(days=1), R.CUTOFF_STEP)
    Xtr = build_training_frame(tr, cuts, horizon=C.HORIZON_DAYS,
                               max_target_date=cut, min_hist_days=R.MIN_HIST_DAYS)
    Xtr = T.drop_cold_training_rows(Xtr, R.DROP_COLD_TRAIN)
    Xte = F.build(tr, te, cut)
    cols = [c for c in F.feature_columns(Xtr, R.FEATURES) if c in Xte.columns]
    Xte = T.align_categories(Xtr, Xte, cols)
    return Xtr, Xte, cols


def predict(Xtr, Xte, tr, cols):
    import lightgbm as lgb

    ytr = np.log1p(Xtr[C.TARGET])
    # Binning does not depend on the seed and costs more than a fit, so the
    # Dataset is built once and shared (see recipe.lgb_params).
    dtr = lgb.Dataset(Xtr[cols], ytr, free_raw_data=False)
    seed_preds = []
    for s in R.SEEDS:
        t0 = time.time()
        m = T.fit(None, None, cols=cols, rounds=R.ROUNDS,
                  params=R.lgb_params(T.PARAMS, s), dtrain=dtr)
        seed_preds.append(m.predict(Xte[cols]))
        print(f"  seed {s}: mean prediction "
              f"{np.expm1(seed_preds[-1]).clip(0).mean():.1f}  ({time.time() - t0:.0f}s)",
              flush=True)
        del m
    # Averaged in LOG space: that is where RMSLE's optimal point estimate lives.
    model_log = np.mean(seed_preds, axis=0)
    print(f"{len(R.SEEDS)} seeds averaged | mean across-seed sd "
          f"{np.std(seed_preds, axis=0, ddof=1).mean():.4f}")

    pred_log = (R.BLEND_ALPHA * model_log
                + (1 - R.BLEND_ALPHA) * Xte["naive_log"].to_numpy())
    pred_log = T.apply_cold_prior(pred_log, Xte, R.COLD_PRIOR, R.COLD_SEAS)
    pred_log = T.apply_boundary(pred_log, Xte, tr, R.BOUNDARY)
    return np.clip(np.expm1(pred_log), 0, None)   # negatives score as 0


def write_submission(Xte, pred, out):
    sub = pd.DataFrame({"id": Xte["id"].astype(str), C.TARGET: pred})
    sub = D.load_sample_submission()[["id"]].merge(sub, on="id", how="left")
    missing = int(sub[C.TARGET].isna().sum())
    if missing:
        print(f"WARNING: {missing:,} ids unmatched -- filling with 0")
        sub[C.TARGET] = sub[C.TARGET].fillna(0)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"wrote {out}  rows={len(sub):,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=C.SUBS / "sub_final.csv")
    ap.add_argument("--digest", type=Path, default=None)
    ap.add_argument("--frames-only", action="store_true")
    a = ap.parse_args()

    R.configure(F)
    print(f"recipe: {R.ROUNDS} rounds x {len(R.SEEDS)} seeds, features={R.FEATURES}, "
          f"params={R.PARAMS}, cold_prior={R.COLD_PRIOR}, cold_seas={R.COLD_SEAS}, "
          f"blend={R.BLEND_ALPHA}, boundary={R.BOUNDARY}")

    t0 = time.time()
    tr, te = D.load_train(), D.load_test()
    Xtr, Xte, cols = build_frames(tr, te)
    print(f"train {len(Xtr):,} rows | test {len(Xte):,} rows | {len(cols)} features "
          f"({sum(F.is_external(c) for c in cols)} external) | {time.time() - t0:.0f}s")

    if a.digest:
        a.digest.parent.mkdir(parents=True, exist_ok=True)
        a.digest.write_text(json.dumps(frames_digest(Xtr, Xte, cols), indent=1))
        print(f"digest -> {a.digest}")
    if a.frames_only:
        return

    pred = predict(Xtr, Xte, tr, cols)
    print(f"prediction: mean={pred.mean():.1f}  median={np.median(pred):.1f}  "
          f"zeros={(pred == 0).sum():,}")
    write_submission(Xte, pred, a.out)
    del Xtr, Xte

    print("\n===== check_submission =====")
    ok = check_submission.check(a.out)
    print("\n===== season_check =====")
    season_check.main(a.out)
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
