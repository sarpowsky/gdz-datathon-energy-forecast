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


def fit(Xtr, ytr, Xva=None, yva=None, cols=None, rounds=3000, params=None,
        init_tr=None, init_va=None, weight_tr=None):
    """init_tr/init_va: optional base margin (log space). When set, boosting
    learns the RESIDUAL from that baseline, and predictions must add it back
    (LightGBM's predict() returns only the boosted part)."""
    p = {**PARAMS, **(params or {})}
    dtr = lgb.Dataset(Xtr[cols], ytr, free_raw_data=False, weight=weight_tr)
    if init_tr is not None:
        dtr.set_init_score(init_tr)
    cbs = [lgb.log_evaluation(200)]
    vs = []
    if Xva is not None:
        dva = lgb.Dataset(Xva[cols], yva, reference=dtr)
        if init_va is not None:
            dva.set_init_score(init_va)
        vs = [dva]
        cbs.append(lgb.early_stopping(150, verbose=True))
    return lgb.train(p, dtr, num_boost_round=rounds, valid_sets=vs, callbacks=cbs)


# Log-space baselines boosting can start from. Boosting then learns the
# RESIDUAL from the baseline, so a row whose features carry no usable signal
# falls back to the baseline instead of to a leaf fitted on other rows.
#
# This matters because of a measured pathology: on the primary fold the model
# scores RMSLE 1.93 on cold-start rows while `lvl_est` -- one of its own input
# columns -- scores 1.85. The boosted model is WORSE than the prior it was
# handed. Cold rows are 11% of training and 22% of the test, so the splits are
# chosen to fit warm rows, and a cold row (every m_* feature NaN) lands in
# whichever leaf the NaN default direction happens to reach.
#
# 'lvl_est'  -- the hierarchy level estimate. For a warm meter it is the
#               meter's own mean; for a cold one it is the nested empirical-Bayes
#               prior (features.NEST_LAYERS). Measured best, see NEXT-STEPS.md.
# 'naive'    -- lvl_est + seasonal deviation. Rejected earlier on the folds, and
#               the cold-row measurement says why: adding the GROUP seasonal
#               index to a cold meter makes it worse (1.849 -> 1.869), because
#               the group's month profile is not that meter's.
# 'g_nested' -- the prior for every row, warm meters included. Diagnostic only.
BASE_MARGINS = {"naive": "naive_log", "lvl_est": "lvl_est", "g_nested": "g_nested"}


def base_margin(X, mode):
    """The log-space baseline boosting starts from."""
    if mode == "none":
        return None
    if mode in BASE_MARGINS:
        return X[BASE_MARGINS[mode]].to_numpy(dtype=float)
    raise ValueError(f"unknown base margin {mode!r}")


def cold_prior_log(X, lam=1.0):
    """The log-space prediction for a meter with NO history.

    `lvl_est` is the nested empirical-Bayes level (features.NEST_LAYERS);
    `seas_dev` is the district x month index, which is how a meter that has
    never lived through a summer inherits one.

    On lambda: the folds prefer lam=0 (flat level, no seasonal shape), but that
    preference is an artefact and must not be believed. At four of the eight
    cutoffs tested `seas_dev` is IDENTICALLY ZERO on cold rows -- history does
    not reach the target months, so the index has no opinion -- and at the rest
    the target window is winter, where it has sd 0.15-0.19 and no real ramp.
    At the REAL cutoff history spans 15 months, so the index covers Apr-Jul and
    implies a Jul-May ramp of +0.625 log units (x1.87) for cold meters. The
    2025 actuals over the same months give +0.647 (x1.91). It is calibrated,
    and dropping it would under-predict cold July rows by ~0.36 log units.
    This is the same own-month-coverage trap that made the naive blend look
    good on two folds and cost 0.023 on the leaderboard -- see NEXT-STEPS.md.
    """
    return (X["lvl_est"].to_numpy(dtype=float)
            + lam * X["seas_dev"].fillna(0).to_numpy(dtype=float))


def apply_cold_prior(pred_log, X, w, lam=1.0):
    """Route rows with no history away from the model.

    Measured on the primary fold: the boosted model scores RMSLE 1.9325 on
    cold rows while this prior scores 1.8690 -- the model is WORSE than an
    estimator built from its own input columns, because splits are chosen to
    fit the 89% of training rows that are warm and a cold row (every m_*
    feature NaN) lands wherever the NaN default direction sends it. Cold rows
    are 22% of the test and ~2/3 of its squared error.

    w is the weight kept on the MODEL for those rows; w=1.0 disables this.
    """
    cold = X["is_cold"].to_numpy() == 1
    if w >= 1.0 or not cold.any():
        return pred_log
    out = np.array(pred_log, dtype=float, copy=True)
    prior = cold_prior_log(X, lam)
    out[cold] = w * out[cold] + (1.0 - w) * prior[cold]
    return out


def summer_weights(X, w):
    """Upweight training rows whose target month falls in the test season
    (Apr-Jul). w=1 disables."""
    if w == 1.0:
        return None
    return np.where(X["month"].isin([4, 5, 6, 7]), float(w), 1.0)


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
        init_tr, init_va = base_margin(Xtr, args.base_margin), base_margin(Xva, args.base_margin)
        model = fit(Xtr, ytr, Xva, yva, cols, rounds=args.rounds,
                    params=json.loads(args.params) if args.params else None,
                    init_tr=init_tr, init_va=init_va,
                    weight_tr=summer_weights(Xtr, args.summer_weight))

        pred_log = model.predict(Xva[cols], num_iteration=model.best_iteration)
        if init_va is not None:
            pred_log = pred_log + init_va
        pred_raw_model = to_raw(pred_log)
        pred_log = apply_cold_prior(pred_log, Xva, args.cold_prior, args.cold_seas)
        pred = to_raw(pred_log)
        truth = Xva[TARGET].values
        res = M.report(truth, pred)
        res_blend = {}
        if args.blend_alpha < 1.0:
            a = args.blend_alpha
            mix = to_raw(a * pred_log + (1 - a) * Xva["naive_log"].to_numpy())
            res_blend = M.report(truth, mix)
        # naive baselines for reference: without and with the weather response
        base = to_raw(Xva["naive_log"].values)
        res_base = M.report(truth, base)
        base_wx = to_raw(Xva["naive_log_wx"].values)
        res_base_wx = M.report(truth, base_wx)
        cold = Xva["is_cold"].values == 1
        res_cold = M.report(truth[cold], pred[cold]) if cold.any() else {}
        res_cold_raw = (M.report(truth[cold], pred_raw_model[cold])
                        if cold.any() and args.cold_prior < 1.0 else {})
        # The prior on the SAME rows. If this beats `cold` the model is
        # degrading its own input on cold start -- see BASE_MARGINS above.
        res_cold_prior = (M.report(truth[cold], to_raw(cold_prior_log(Xva, args.cold_seas)[cold]))
                          if cold.any() else {})
        results[name] = dict(model=res, naive=res_base, naive_wx=res_base_wx,
                             cold=res_cold, cold_prior=res_cold_prior,
                             cold_model_only=res_cold_raw,
                             cold_prior_w=args.cold_prior, cold_seas=args.cold_seas,
                             warm=(M.report(truth[~cold], pred[~cold]) if (~cold).any() else {}),
                             blend=res_blend,
                             blend_alpha=args.blend_alpha,
                             best_iter=model.best_iteration,
                             secs=round(time.time() - t0))
        print(f"\n[{name}] model    : " + "  ".join(f"{k}={v:.4f}" for k, v in res.items()))
        if res_blend:
            print(f"[{name}] blend{args.blend_alpha}: " +
                  "  ".join(f"{k}={v:.4f}" for k, v in res_blend.items()))
        print(f"[{name}] naive    : " + "  ".join(f"{k}={v:.4f}" for k, v in res_base.items()))
        print(f"[{name}] naive+wx : " + "  ".join(f"{k}={v:.4f}" for k, v in res_base_wx.items()))
        if res_cold:
            print(f"[{name}] cold  : " + "  ".join(f"{k}={v:.4f}" for k, v in res_cold.items())
                  + f"  (n={int(cold.sum()):,})")
            if res_cold_raw:
                print(f"[{name}] cold, model only (before routing): "
                      f"rmsle={res_cold_raw['rmsle']:.4f}")
            print(f"[{name}] cold prior(lvl_est+{args.cold_seas:g}*seas): "
                  f"rmsle={res_cold_prior['rmsle']:.4f}"
                  + ("   <-- MODEL IS WORSE THAN ITS OWN PRIOR ON COLD ROWS"
                     if res_cold_prior['rmsle'] < res_cold['rmsle'] else ""))
            print(f"[{name}] warm  : rmsle="
                  f"{M.report(truth[~cold], pred[~cold])['rmsle']:.4f}  (n={int((~cold).sum()):,})")
        imp = pd.Series(model.feature_importance("gain"), index=cols).sort_values(ascending=False)
        print(f"\n[{name}] top 20 features by gain:\n{imp.head(20).round(0).to_string()}")
        suffix = ("" if args.features == "all" else f"_{args.features}") + (
            "" if args.tag == "v1" else f"_{args.tag}")
        model.save_model(str(MODELS / f"lgb_{name}{suffix}.txt"))

    suffix = ("" if args.features == "all" else f"_{args.features}") + (
        "" if args.tag == "v1" else f"_{args.tag}")
    # fold name goes in the filename: running one fold at a time with a fixed
    # --tag otherwise silently overwrites the previous fold's results.
    suffix += "_" + "_".join(results)
    (MODELS / f"cv_results{suffix}.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> models/cv_results{suffix}.json")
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
    init_tr, init_te = base_margin(Xtr, args.base_margin), base_margin(Xte, args.base_margin)
    model = fit(Xtr, ytr, cols=cols, rounds=rounds,
                params=json.loads(args.params) if args.params else None,
                init_tr=init_tr,
                weight_tr=summer_weights(Xtr, args.summer_weight))
    pred_log = model.predict(Xte[cols])
    if init_te is not None:
        pred_log = pred_log + init_te
    if args.cold_prior < 1.0:
        n_cold = int((Xte["is_cold"].to_numpy() == 1).sum())
        print(f"cold routing: {n_cold:,} rows ({n_cold / len(Xte):.1%}) -> "
              f"{args.cold_prior:g}*model + {1 - args.cold_prior:g}*"
              f"(lvl_est + {args.cold_seas:g}*seas_dev)")
    pred_log = apply_cold_prior(pred_log, Xte, args.cold_prior, args.cold_seas)
    if args.blend_alpha < 1.0:
        # log-space ensemble with the naive: buys its seasonal robustness on
        # the Apr-Jul transition at a small cost on stable windows. The weight
        # is measured, not chosen -- see src/blend_sweep.py and NEXT-STEPS.md.
        a = args.blend_alpha
        print(f"blending: {a} * model + {1 - a:.2f} * naive_log")
        pred_log = a * pred_log + (1 - a) * Xte["naive_log"].to_numpy()
    pred = to_raw(pred_log)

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
    ap.add_argument("--features", choices=["all", "base", "noagri", "agrilite"],
                    default="all",
                    help="'base' drops every external-data column (weather, "
                         "calendar structure, weather-response betas) for A/B")
    ap.add_argument("--base-margin", choices=["none", "naive", "lvl_est", "g_nested"],
                    default="none",
                    help="train on the residual from this log-space baseline "
                         "instead of the raw level; predictions add it back")
    ap.add_argument("--cold-prior", type=float, default=1.0,
                    help="weight kept on the MODEL for rows with no history "
                         "(is_cold==1); 1.0 disables, 0.0 replaces them with "
                         "the hierarchical prior entirely")
    ap.add_argument("--cold-seas", type=float, default=1.0,
                    help="weight on seas_dev inside that prior; 1.0 keeps the "
                         "district-month seasonal shape (see cold_prior_log)")
    ap.add_argument("--summer-weight", type=float, default=1.0,
                    help="sample-weight multiplier for training rows whose "
                         "month is Apr-Jul (the test season)")
    ap.add_argument("--blend-alpha", type=float, default=1.0,
                    help="full fit only: blend alpha*model + (1-alpha)*naive "
                         "in log space before writing the submission")
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True); SUBS.mkdir(exist_ok=True)
    print(f"METRIC={METRIC}  LOG_TARGET={LOG_TARGET}")
    run_full(a) if a.full else run_folds(a)
