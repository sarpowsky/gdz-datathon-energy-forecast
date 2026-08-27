"""How sensitive is fold RMSLE to the number of boosting rounds?

The full fit (train.py --full) has no validation set, so its --rounds is an
unanchored guess, while the folds' early-stopped best iterations disagree
wildly (155 .. 2974). This script trains a fold WITHOUT early stopping and
records the validation curve every iteration, so the choice of rounds for the
full fit can be read off a measured curve instead of assumed.

The recorded per-iteration metric is RMSE in log1p space, which equals RMSLE
up to the clip-negatives-at-0 rule; exact RMSLE is printed at checkpoints to
confirm the mapping. Output: models/rounds_curve_<fold>.json + a console table.

Usage:
  .venv/bin/python src/rounds_curve.py --fold dec_mar_2026 --rounds 3000 \
      --params '{"learning_rate":0.02,"num_leaves":63,"min_data_in_leaf":300,"feature_fraction":0.7}'
"""
import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as D
import features as F
import metrics as M
import train as T
from config import DATE, MODELS, TARGET
from samples import build_training_frame, rolling_cutoffs
from validation import make_folds


def main(args):
    tr = D.load_train()
    for name, cut, hist, valid in make_folds(tr):
        if name != args.fold:
            continue
        t0 = time.time()
        tr_cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=args.min_hist),
                                  cut - pd.Timedelta(days=1), args.cutoff_step)
        Xtr = build_training_frame(tr, tr_cuts, horizon=args.horizon,
                                   max_target_date=cut, min_hist_days=args.min_hist)
        Xva = F.build(hist, valid, cut)
        cols = [c for c in F.feature_columns(Xtr, "all") if c in Xva.columns]
        Xva = T.align_categories(Xtr, Xva, cols)
        ytr, yva = np.log1p(Xtr[TARGET]), np.log1p(Xva[TARGET])
        print(f"[{name}] train rows {len(Xtr):,} | valid rows {len(Xva):,} | "
              f"feats {len(cols)}")

        p = {**T.PARAMS, **(json.loads(args.params) if args.params else {})}
        init_tr = T.base_margin(Xtr, args.base_margin)
        init_va = T.base_margin(Xva, args.base_margin)
        rec = {}
        dtr = lgb.Dataset(Xtr[cols], ytr, free_raw_data=False)
        if init_tr is not None:
            dtr.set_init_score(init_tr)
        dva = lgb.Dataset(Xva[cols], yva, reference=dtr)
        if init_va is not None:
            dva.set_init_score(init_va)
        model = lgb.train(p, dtr, num_boost_round=args.rounds, valid_sets=[dva],
                          callbacks=[lgb.record_evaluation(rec),
                                     lgb.log_evaluation(500)])

        curve = rec["valid_0"]["rmse"]
        best_i = int(np.argmin(curve)) + 1
        truth = Xva[TARGET].values

        # exact RMSLE (with the clip-at-0 rule) at reference checkpoints
        checks = sorted({c for c in args.checkpoints if c <= args.rounds}
                        | {best_i, args.rounds})
        naive_log = Xva["naive_log"].to_numpy()
        a = args.blend_alpha
        rows = []
        for k in checks:
            pred_log = model.predict(Xva[cols], num_iteration=k)
            if init_va is not None:
                pred_log = pred_log + init_va
            pred = T.to_raw(pred_log)
            blend = T.to_raw(a * pred_log + (1 - a) * naive_log)
            rows.append({"rounds": k, "rmsle": M.rmsle(truth, pred),
                         f"rmsle_blend{a}": M.rmsle(truth, blend),
                         "log_rmse": curve[k - 1]})
        tab = pd.DataFrame(rows).set_index("rounds")
        print(f"\n[{name}] argmin of the recorded curve: iteration {best_i} "
              f"(log-rmse {curve[best_i-1]:.5f})")
        print(tab.round(5).to_string())

        suffix = "" if args.base_margin == "none" else f"_{args.base_margin}"
        out = MODELS / f"rounds_curve_{name}{suffix}.json"
        out.write_text(json.dumps({
            "fold": name, "params": p, "train_rows": len(Xtr),
            "best_iter": best_i, "curve_log_rmse": curve,
            "checkpoints": rows, "secs": round(time.time() - t0),
        }, indent=2))
        print(f"\nSaved -> {out}  ({round(time.time() - t0)}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--cutoff-step", type=int, default=30)
    ap.add_argument("--horizon", type=int, default=122)
    ap.add_argument("--min-hist", type=int, default=120)
    ap.add_argument("--params", default=None)
    ap.add_argument("--base-margin", choices=["none", "naive"], default="none")
    ap.add_argument("--blend-alpha", type=float, default=0.7,
                    help="also report the model+naive blend at this weight")
    ap.add_argument("--checkpoints", type=lambda s: [int(x) for x in s.split(",")],
                    default=[100, 200, 300, 400, 600, 800, 1200, 1600, 2000, 2500, 3000])
    main(ap.parse_args())
