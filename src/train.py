"""Train LightGBM on the cutoff-frozen feature set and report all metrics.

This is the EXPERIMENT harness. Its defaults are where the experiments
started, not the final recipe: the final submission is src/reproduce.py,
configured by src/recipe.py.

Usage:
  python src/train.py                 # run every validation fold
  python src/train.py --fold dec_mar_2026
  python src/train.py --full          # fit on all data, write a submission

The closest --fold run to the final recipe (one seed, fixed rounds):
  python src/train.py --fold dec_mar_2026 --features agrilite --rounds 3000 \
      --cold-prior 0.0 --early-stop none \
      --params '{"learning_rate":0.02,"num_leaves":31,"min_data_in_leaf":100,"feature_fraction":0.7}'
The active-fleet prior refinements (recipe.configure) are not exposed as
flags, so its cold rows differ from the final recipe's.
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
from validation import make_folds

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
        init_tr=None, init_va=None, weight_tr=None, es_mask=None, dtrain=None):
    """init_tr/init_va: optional base margin (log space). When set, boosting
    learns the RESIDUAL from that baseline, and predictions must add it back
    (LightGBM's predict() returns only the boosted part).

    es_mask: boolean mask over Xva selecting the rows that drive EARLY
    STOPPING. Predictions are still produced for all of Xva; this only changes
    which rows the stopping rule listens to. See early_stop_mask().

    dtrain: a prebuilt lgb.Dataset to train on instead of binning Xtr[cols]
    again. Binning a 3.5M x 165 frame costs more than the boosting for a
    multi-seed ensemble, and the bins do not depend on the seed -- so build it
    once and pass it k times. When given, Xtr/ytr/weight_tr/init_tr are unused;
    fold that information into the Dataset before passing it. Measured need:
    ledger section k."""
    p = {**PARAMS, **(params or {})}
    if dtrain is not None:
        dtr = dtrain
    else:
        dtr = lgb.Dataset(Xtr[cols], ytr, free_raw_data=False, weight=weight_tr)
        if init_tr is not None:
            dtr.set_init_score(init_tr)
    cbs = [lgb.log_evaluation(200)]
    vs = []
    if Xva is not None:
        Xes, yes_, init_es = Xva, yva, init_va
        if es_mask is not None:
            es_mask = np.asarray(es_mask, dtype=bool)
            Xes = Xva[es_mask]
            yes_ = np.asarray(yva)[es_mask]
            init_es = None if init_va is None else np.asarray(init_va)[es_mask]
        dva = lgb.Dataset(Xes[cols], yes_, reference=dtr)
        if init_es is not None:
            dva.set_init_score(init_es)
        vs = [dva]
        cbs.append(lgb.early_stopping(150, verbose=True))
    return lgb.train(p, dtr, num_boost_round=rounds, valid_sets=vs, callbacks=cbs)


# --- which validation rows may stop training -------------------------------
# FIXED 2026-08-30. Until now the fold harness early-stopped on the WHOLE
# validation set, cold rows included. With --cold-prior 0.0 every cold row's
# model prediction is thrown away and replaced by the hierarchical prior, so
# the stopping rule was being driven by a population the model is never used
# for -- and it stopped far too early for the rows that do ship.
#
# Measured cost, warm RMSLE, early-stopped on all rows vs a fixed 2000 rounds:
#
#   dec_mar_2026  0.7400 -> 0.7233   (stopped at 295)
#   sep_dec_2025  0.9396 -> 0.8678   (stopped at 164)
#   aug_sep_2025  0.6476 -> 0.6468   (stopped at 1992)
#
# So every warm fold number recorded before this date is PESSIMISTIC, by up to
# 0.072. `sep_dec_2025` stopping at ~160 rounds is a better explanation for
# "the model loses to the naive on that fold" than anything about its cold
# share. The full fit (run_full) uses no early stopping at all -- ROUNDS is
# fixed -- so '--early-stop none' is the arm that describes what actually
# ships, and 'auto' is the closest early-stopping approximation to it.
def early_stop_mask(Xva, mode, cold_prior):
    """None = stop on every validation row; a boolean mask = stop on those.

    'auto'  the rows whose MODEL prediction survives routing. Identical to
            'warm' when --cold-prior < 1, to 'all' otherwise.
    'warm'  warm rows only, whatever the routing weight.
    'all'   the pre-2026-08-30 behaviour. Kept only to reproduce old numbers.
    'none'  handled by the caller: no validation set is passed to fit(), so
            training runs the full --rounds. This is what run_full does.
    """
    if mode == "all" or "is_cold" not in Xva.columns:
        return None
    if mode == "auto" and cold_prior >= 1.0:
        return None
    return Xva["is_cold"].to_numpy() != 1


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
#               prior (features.NEST_LAYERS). Measured best.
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

    `g_nested_active` is the nested empirical-Bayes level (features.NEST_LAYERS)
    fitted on the meters still reporting at the cutoff; `seas_dev` is the
    district x month index, which is how a meter that has never lived through a
    summer inherits one.

    On the active-fleet restriction: the flat prior was fitted over every meter
    in history, 13.8% of which had gone dark (mean log level 5.641 against
    6.406 for the active fleet), so it under-estimated a brand-new meter by
    +0.319 log units on average. Restricting the fit cuts that to +0.092 and
    lowers cold-row RMSLE 1.9334 -> 1.9127, winning at all five cutoffs tested.
    See features.PRIOR_ACTIVE_DAYS; set it to None to fall back to `lvl_est`.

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
    good on two folds and cost 0.023 on the leaderboard -- see
    docs/MODELING-PLAN.md, "What the ledger established".
    """
    lvl = (X["g_nested_active"] if "g_nested_active" in X.columns
           else X["lvl_est"]).to_numpy(dtype=float)
    return lvl + lam * X["seas_dev"].fillna(0).to_numpy(dtype=float)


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


# --- partial reads at the edges of a meter's active window -------------------
# A meter's first and last recorded day are half-day reads, not full days. This
# is a property of the metering calendar, not of consumption, and it is visible
# in train as a clean step against the meter's own interior rows:
#
#   run START only   n=4,868  mean -0.622 log units (raw ratio 0.545)
#   run END only     n=3,008  mean -0.993            (raw ratio 0.339)
#   single-day run   n=  462  mean -1.813
#   interior rows    n=1.21M  mean -0.000            (raw ratio 1.000)
#
# The control that makes this a read artefact rather than a plateau artefact:
# runs that end at a FRAME edge (2025-01-01, 2026-03-31) -- where the meter is
# still active and only the file stops -- show -0.072 and -0.055, i.e. nothing.
#
# The test frame carries the same structure, and which (tanim, tarih) pairs
# exist is an INPUT: it is a function of the row's own existence, never of
# `tuketim`, so check_leakage's future-blindness test is unaffected by it
# (poisoning post-cutoff targets does not move which rows exist).
#
# 4,764 test rows (0.667%) are uncensored boundaries. Worth about -0.0017 RMSLE.
BOUNDARY_SHIFT = {"start": -0.622, "end": -0.993, "solo": -1.813}


def boundary_shift(frame, hist=None):
    """Per-row log-space shift for partial reads at the edges of a run.

    A row is a run START unless the meter has a row on the previous calendar
    day somewhere in hist+frame; a run END unless it has one on the next day
    inside the frame. Rows on the frame's last date are CENSORED -- the meter
    may well continue past the end of the file, so nothing is claimed about
    them. The same rule applies to a training block and to the real test.
    """
    f = frame[[ID, DATE]].copy()
    f["_i"] = np.arange(len(f))
    f = f.sort_values([ID, DATE])
    prev = f.groupby(ID, observed=True)[DATE].shift(1)
    nxt = f.groupby(ID, observed=True)[DATE].shift(-1)
    start = prev.isna() | ((f[DATE] - prev).dt.days > 1)
    if hist is not None and len(hist):
        # a meter observed on the day before the frame opens is continuing, not
        # starting: its first frame row is censored, exactly like the last one.
        last_hist = hist.groupby(ID, observed=True)[DATE].max()
        cont = (f[DATE] - f[ID].map(last_hist)).dt.days.eq(1)
        start &= ~cont.fillna(False)
    end = (nxt.isna() | ((nxt - f[DATE]).dt.days > 1)) & (f[DATE] != f[DATE].max())

    out = np.zeros(len(f))
    out[(start & end).to_numpy()] = BOUNDARY_SHIFT["solo"]
    out[(start & ~end).to_numpy()] = BOUNDARY_SHIFT["start"]
    out[(~start & end).to_numpy()] = BOUNDARY_SHIFT["end"]
    return pd.Series(out, index=f["_i"].to_numpy()).sort_index().to_numpy()


def apply_boundary(pred_log, frame, hist, on):
    if not on:
        return pred_log
    sh = boundary_shift(frame, hist)
    n = int((sh != 0).sum())
    print(f"boundary correction: {n:,} rows ({n / len(sh):.3%}) shifted "
          f"(start/end/solo = {BOUNDARY_SHIFT})")
    return np.asarray(pred_log, dtype=float) + sh


# --- cold rows in the TRAINING frame ---------------------------------------
# Every is_cold row is routed to the prior at test time (--cold-prior 0.0), so
# its model prediction is discarded. It cannot help the rows it is routed off,
# and it pulls splits toward a population the model is never used for: a cold
# row has every m_* feature NaN and lands wherever the NaN default direction
# sends it.
#
# Two confounds had to be removed before the measurement meant anything.
#
#   1. EARLY STOPPING. The fold harness used to early-stop on a validation set
#      that INCLUDES cold rows, so the stopping rule was driven by rows we
#      discard -- and it stopped far too early for warm performance. FIXED
#      2026-08-30: see early_stop_mask() above, --early-stop now defaults to
#      'auto' (warm rows only whenever --cold-prior < 1). The measurement below
#      predates the fix but was already taken at fixed 2000 rounds, so it is
#      unaffected by it.
#   2. FRAME SIZE. Dropping the same NUMBER of random WARM rows on
#      dec_mar_2026 gives warm 0.7418 against 0.7400 for keeping everything --
#      no gain. So the effect is the coldness, not the row count.
#
# Measured at the shipping configuration (fixed 2000 rounds, 2 seeds):
#
#   fold           cold share of train   keep     drop     delta
#   aug_sep_2025          6.8%          0.6468   0.6692   +0.0225
#   sep_dec_2025          8.6%          0.8678   0.8655   -0.0023
#   dec_mar_2026         11.3%          0.7233   0.7097   -0.0136
#   real full fit        14.0%             -        -        -
#
# Monotone in the cold share, crossing over at ~8.7%. Cold rows are identical
# in both arms (they are routed), so this is a clean warm-row effect.
#
# TRANSFER: this is a fold-score delta whose mechanism variable IS measurable
# at the real cutoff (14.0%) but which EXTRAPOLATES past all three folds, and
# the sign flips inside the measured range. Quote the sign with confidence --
# the real cutoff sits far on the favourable side of a crossover located by
# three points -- and do NOT quote the magnitude as a floor. Board estimate:
# -0.007 taking dec_mar_2026 as-is, -0.018 on the monotone extrapolation.
#
# Unlike --min-hist, this was measured AT rounds=2000, so the round count does
# not need re-deriving. Unlike --cold-prior it DOES change the training frame,
# so warm rows are not bit-identical and it is not pure post-processing.
def drop_cold_training_rows(X, on):
    """Remove no-history rows from a training frame. Test-time behaviour is
    unaffected -- those rows are routed to the prior either way."""
    if not on:
        return X
    keep = (X["is_cold"].to_numpy() != 1)
    n = int((~keep).sum())
    print(f"dropping {n:,} cold training rows ({n / len(X):.1%}); "
          f"{int(keep.sum()):,} remain")
    return X[keep].reset_index(drop=True)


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
        print(f"\n=== fold {name} | cutoff {cut.date()} | "
              f"hist {len(hist):,} valid {len(valid):,} ===")

        # Training cutoffs must sit far enough back that their target windows
        # stop before the validation window opens -- otherwise the fold leaks.
        tr_cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=args.min_hist),
                                  cut - pd.Timedelta(days=1), args.cutoff_step)
        print(f"[{name}] training cutoffs: {[str(c.date()) for c in tr_cuts]}")
        Xtr = build_training_frame(tr, tr_cuts, horizon=args.horizon, max_target_date=cut,
                                   min_hist_days=args.min_hist)
        Xtr = drop_cold_training_rows(Xtr, args.drop_cold_train)
        Xva = F.build(hist, valid, cut)
        cols = [c for c in F.feature_columns(Xtr, args.features) if c in Xva.columns]
        Xva = align_categories(Xtr, Xva, cols)
        n_ext = sum(F.is_external(c) for c in cols)
        print(f"[{name}] train rows {len(Xtr):,} | valid rows {len(Xva):,} | "
              f"feats {len(cols)} ({n_ext} external, mode={args.features})")

        ytr = np.log1p(Xtr[TARGET]) if LOG_TARGET else Xtr[TARGET]
        yva = np.log1p(Xva[TARGET]) if LOG_TARGET else Xva[TARGET]
        init_tr, init_va = base_margin(Xtr, args.base_margin), base_margin(Xva, args.base_margin)
        # 'none' passes no validation set at all, so training runs the full
        # --rounds -- the arm that matches run_full. Otherwise the mask decides
        # which rows the stopping rule may listen to (see early_stop_mask).
        es = args.early_stop
        es_mask = early_stop_mask(Xva, es, args.cold_prior)
        if es == "none":
            print(f"[{name}] early stopping OFF -- fixed {args.rounds} rounds "
                  f"(matches the full fit)")
        else:
            n_es = len(Xva) if es_mask is None else int(es_mask.sum())
            print(f"[{name}] early stopping on {n_es:,} of {len(Xva):,} "
                  f"validation rows (mode={es})")
        model = fit(Xtr, ytr,
                    None if es == "none" else Xva, None if es == "none" else yva,
                    cols, rounds=args.rounds,
                    params=json.loads(args.params) if args.params else None,
                    init_tr=init_tr, init_va=None if es == "none" else init_va,
                    weight_tr=summer_weights(Xtr, args.summer_weight),
                    es_mask=es_mask)

        n_it = model.best_iteration if (model.best_iteration or 0) > 0 else None
        pred_log = model.predict(Xva[cols], num_iteration=n_it)
        if init_va is not None:
            pred_log = pred_log + init_va
        pred_raw_model = to_raw(pred_log)
        pred_log = apply_cold_prior(pred_log, Xva, args.cold_prior, args.cold_seas)
        pred_log = apply_boundary(pred_log, Xva, hist, args.boundary)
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
                             early_stop=args.early_stop,
                             rounds=args.rounds,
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
    Xtr = drop_cold_training_rows(Xtr, args.drop_cold_train)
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
    pred_log = apply_boundary(pred_log, Xte, tr, args.boundary)
    if args.blend_alpha < 1.0:
        # log-space ensemble with the naive: buys its seasonal robustness on
        # the Apr-Jul transition at a small cost on stable windows. The weight
        # is measured, not chosen -- see src/blend_sweep.py. The leaderboard
        # later rejected it (docs/LEDGER.md #2); the default is 1.0.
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
    ap.add_argument("--full", action="store_true",
                    help="fit on all history and write a submission with THESE "
                         "flags; the final submission is src/reproduce.py")
    ap.add_argument("--rounds", type=int, default=3000,
                    help="boosting rounds; the upper bound when early stopping")
    ap.add_argument("--train-window", type=int, default=365)
    ap.add_argument("--cutoff-step", type=int, default=30)
    ap.add_argument("--horizon", type=int, default=122)
    ap.add_argument("--min-hist", type=int, default=120)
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
    ap.add_argument("--drop-cold-train", action="store_true",
                    help="drop is_cold rows from the TRAINING frame; they are "
                         "routed to the prior at test time anyway (see "
                         "drop_cold_training_rows)")
    ap.add_argument("--early-stop", choices=["auto", "warm", "all", "none"],
                    default="auto",
                    help="folds only: which validation rows drive early "
                         "stopping. 'auto' uses the rows whose model "
                         "prediction survives routing (warm only when "
                         "--cold-prior < 1); 'none' disables it and runs the "
                         "full --rounds, matching the full fit; 'all' is the "
                         "pre-2026-08-30 behaviour and is biased (see "
                         "early_stop_mask)")
    ap.add_argument("--boundary", action="store_true",
                    help="shift predictions on partial-read rows at the edges "
                         "of each meter's active window (see BOUNDARY_SHIFT)")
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
