"""Train LightGBM on the cutoff-frozen feature set and report all metrics.

Usage:
  python src/train.py                 # run every validation fold
  python src/train.py --fold apr_jul_2025
  python src/train.py --full          # fit on all data, write a submission
"""
import argparse
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import data as D
import features as F
import metrics as M
from config import (DATE, ID, LOG_TARGET, METRIC, MODELS, SEED, SUBS, TARGET,
                    TEST_END, TEST_START, TRAIN_END)
from samples import build_training_frame, rolling_cutoffs
from validation import holdout_cold_meters, make_folds

PARAMS = dict(
    objective="regression",           # L2 on log1p == RMSLE on raw scale
    metric="rmse",
    learning_rate=0.05,
    num_leaves=255,
    min_data_in_leaf=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    max_cat_threshold=64,
    cat_smooth=20,
    num_threads=0,
    verbosity=-1,
    seed=SEED,
)


def fit(Xtr, ytr, Xva=None, yva=None, cols=None, rounds=3000, params=None):
    p = {**PARAMS, **(params or {})}
    dtr = lgb.Dataset(Xtr[cols], ytr, free_raw_data=False)
    cbs = [lgb.log_evaluation(200)]
    vs = []
    if Xva is not None:
        vs = [lgb.Dataset(Xva[cols], yva, reference=dtr)]
        cbs.append(lgb.early_stopping(150, verbose=True))
    return lgb.train(p, dtr, num_boost_round=rounds, valid_sets=vs, callbacks=cbs)


def align_categories(Xtr, Xother, cols):
    """LightGBM needs identical category dtypes between fit and predict."""
    Xother = Xother.copy()
    for c in cols:
        if str(Xtr[c].dtype) == "category":
            Xother[c] = Xother[c].astype("string").astype(
                pd.CategoricalDtype(categories=Xtr[c].cat.categories))
    return Xother


def to_raw(pred):
    return np.clip(np.expm1(pred), 0, None) if LOG_TARGET else np.clip(pred, 0, None)


def run_folds(args):
    tr = D.load_train()
    results = {}
    for name, cut, hist, valid in make_folds(tr):
        if args.fold and name != args.fold:
            continue
        t0 = time.time()
        if args.simulate_cold:
            hist, hidden = holdout_cold_meters(hist, valid)
            print(f"[{name}] simulating cold start: hid {len(hidden)} meters")
        print(f"\n=== fold {name} | cutoff {cut.date()} | "
              f"hist {len(hist):,} valid {len(valid):,} ===")

        # Training cutoffs must sit far enough back that their target windows
        # stop before the validation window opens -- otherwise the fold leaks.
        tr_cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=args.min_hist),
                                  cut - pd.Timedelta(days=1), args.cutoff_step)
        print(f"[{name}] training cutoffs: {[str(c.date()) for c in tr_cuts]}")
        Xtr = build_training_frame(tr, tr_cuts, horizon=args.horizon, max_target_date=cut,
                                   min_hist_days=args.min_hist)
        Xva = F.build(hist, valid, cut)
        cols = [c for c in F.feature_columns(Xtr, args.features) if c in Xva.columns]
        Xva = align_categories(Xtr, Xva, cols)
        n_ext = sum(F.is_external(c) for c in cols)
        print(f"[{name}] train rows {len(Xtr):,} | valid rows {len(Xva):,} | "
              f"feats {len(cols)} ({n_ext} external, mode={args.features})")

        ytr = np.log1p(Xtr[TARGET]) if LOG_TARGET else Xtr[TARGET]
        yva = np.log1p(Xva[TARGET]) if LOG_TARGET else Xva[TARGET]
        model = fit(Xtr, ytr, Xva, yva, cols, rounds=args.rounds,
                    params=json.loads(args.params) if args.params else None)

        pred = to_raw(model.predict(Xva[cols], num_iteration=model.best_iteration))
        truth = Xva[TARGET].values
        res = M.report(truth, pred)
        # naive baselines for reference: without and with the weather response
        base = to_raw(Xva["naive_log"].values)
        res_base = M.report(truth, base)
        base_wx = to_raw(Xva["naive_log_wx"].values)
        res_base_wx = M.report(truth, base_wx)
        cold = Xva["is_cold"].values == 1
        res_cold = M.report(truth[cold], pred[cold]) if cold.any() else {}
        results[name] = dict(model=res, naive=res_base, naive_wx=res_base_wx,
                             cold=res_cold, best_iter=model.best_iteration,
                             secs=round(time.time() - t0))
        print(f"\n[{name}] model    : " + "  ".join(f"{k}={v:.4f}" for k, v in res.items()))
        print(f"[{name}] naive    : " + "  ".join(f"{k}={v:.4f}" for k, v in res_base.items()))
        print(f"[{name}] naive+wx : " + "  ".join(f"{k}={v:.4f}" for k, v in res_base_wx.items()))
        if res_cold:
            print(f"[{name}] cold  : " + "  ".join(f"{k}={v:.4f}" for k, v in res_cold.items())
                  + f"  (n={int(cold.sum()):,})")
        imp = pd.Series(model.feature_importance("gain"), index=cols).sort_values(ascending=False)
        print(f"\n[{name}] top 20 features by gain:\n{imp.head(20).round(0).to_string()}")
        model.save_model(str(MODELS / f"lgb_{name}{'' if args.features == 'all' else '_' + args.features}.txt"))

    tag = "" if args.features == "all" else f"_{args.features}"
    (MODELS / f"cv_results{tag}.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> models/cv_results{tag}.json")
    return results


def run_full(args):
    tr, te = D.load_train(), D.load_test()
    cut = pd.Timestamp(TRAIN_END)
    print(f"Full fit | cutoff {cut.date()} | train {len(tr):,} test {len(te):,}")
    tr_cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=args.min_hist),
                              cut - pd.Timedelta(days=1), args.cutoff_step)
    print(f"training cutoffs: {[str(c.date()) for c in tr_cuts]}")
    Xtr = build_training_frame(tr, tr_cuts, horizon=args.horizon, max_target_date=cut,
                               min_hist_days=args.min_hist)
    Xte = F.build(tr, te, cut)
    cols = [c for c in F.feature_columns(Xtr, args.features) if c in Xte.columns]
    Xte = align_categories(Xtr, Xte, cols)
    print(f"train rows {len(Xtr):,} | test rows {len(Xte):,} | feats {len(cols)}")
    ytr = np.log1p(Xtr[TARGET]) if LOG_TARGET else Xtr[TARGET]

    rounds = args.rounds
    model = fit(Xtr, ytr, cols=cols, rounds=rounds,
                params=json.loads(args.params) if args.params else None)
    pred = to_raw(model.predict(Xte[cols]))

    sub = pd.DataFrame({"id": Xte["id"].astype(str), TARGET: pred})
    sample = D.load_sample_submission()
    sub = sample[["id"]].merge(sub, on="id", how="left")
    missing = sub[TARGET].isna().sum()
    if missing:
        print(f"WARNING: {missing} ids unmatched -- filling with 0")
        sub[TARGET] = sub[TARGET].fillna(0)
    out = SUBS / f"sub_lgb_{args.tag}.csv"
    sub.to_csv(out, index=False)
    model.save_model(str(MODELS / f"lgb_full_{args.tag}.txt"))
    print(f"rows={len(sub):,}  mean={sub[TARGET].mean():.1f}  "
          f"median={sub[TARGET].median():.1f}  zeros={(sub[TARGET]==0).sum():,}")
    print("Wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default=None)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--train-window", type=int, default=365)
    ap.add_argument("--cutoff-step", type=int, default=30)
    ap.add_argument("--horizon", type=int, default=122)
    ap.add_argument("--min-hist", type=int, default=120)
    ap.add_argument("--simulate-cold", action="store_true")
    ap.add_argument("--params", default=None,
                    help='JSON overrides for PARAMS, e.g. \'{"num_leaves":63}\'')
    ap.add_argument("--features", choices=["all", "base"], default="all",
                    help="'base' drops every external-data column (weather, "
                         "calendar structure, weather-response betas) for A/B")
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True); SUBS.mkdir(exist_ok=True)
    print(f"METRIC={METRIC}  LOG_TARGET={LOG_TARGET}")
    run_full(a) if a.full else run_folds(a)
