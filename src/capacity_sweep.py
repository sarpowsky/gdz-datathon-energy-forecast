"""Sweep LightGBM capacity on a fold, reporting pure and blended RMSLE.

num_leaves=63 / min_data_in_leaf=300 was picked from a coarse look, not a
sweep (NEXT-STEPS.md #3). This builds each fold's training frame ONCE and
trains every configuration on it, so a 5-config sweep costs one feature build
plus five fits. Selection metric: the 0.7 model + 0.3 naive log-space blend
(what we actually submit), with the pure model shown alongside.

Usage:
  .venv/bin/python src/capacity_sweep.py --folds dec_mar_2026,aug_sep_2025
"""
import argparse
import json
import sys
import time
from pathlib import Path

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

CONFIGS = [
    {"num_leaves": 63, "min_data_in_leaf": 300},   # current
    {"num_leaves": 31, "min_data_in_leaf": 300},
    {"num_leaves": 127, "min_data_in_leaf": 300},
    {"num_leaves": 63, "min_data_in_leaf": 100},
    {"num_leaves": 63, "min_data_in_leaf": 1000},
]
BASE = {"learning_rate": 0.02, "feature_fraction": 0.7}


def main(args):
    tr = D.load_train()
    want = set(args.folds.split(","))
    out = {}
    for name, cut, hist, valid in make_folds(tr):
        if name not in want:
            continue
        tr_cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=120),
                                  cut - pd.Timedelta(days=1), 30)
        Xtr = build_training_frame(tr, tr_cuts, horizon=122,
                                   max_target_date=cut, min_hist_days=120)
        Xva = F.build(hist, valid, cut)
        cols = [c for c in F.feature_columns(Xtr, "all") if c in Xva.columns]
        Xva = T.align_categories(Xtr, Xva, cols)
        ytr, yva = np.log1p(Xtr[TARGET]), np.log1p(Xva[TARGET])
        truth = Xva[TARGET].values
        naive = Xva["naive_log"].to_numpy()
        print(f"\n=== {name}: train {len(Xtr):,} rows, {len(cols)} feats ===")

        rows = []
        for cfg in CONFIGS:
            t0 = time.time()
            p = {**BASE, **cfg, "num_threads": args.threads}
            model = T.fit(Xtr, ytr, Xva, yva, cols, rounds=args.rounds, params=p)
            pl = model.predict(Xva[cols], num_iteration=model.best_iteration)
            r = {**cfg,
                 "rmsle": M.rmsle(truth, T.to_raw(pl)),
                 "rmsle_blend0.7": M.rmsle(truth, T.to_raw(0.7 * pl + 0.3 * naive)),
                 "best_iter": model.best_iteration,
                 "secs": round(time.time() - t0)}
            rows.append(r)
            print(f"  {cfg} -> model {r['rmsle']:.4f}  blend {r['rmsle_blend0.7']:.4f}  "
                  f"it {r['best_iter']}")
        out[name] = rows
        print(f"\n[{name}] capacity sweep:")
        print(pd.DataFrame(rows).to_string(index=False))

    p = MODELS / "capacity_sweep.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="dec_mar_2026,aug_sep_2025")
    ap.add_argument("--rounds", type=int, default=5000)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--configs", default=None,
                    help="JSON list of param dicts; replaces the default grid")
    args = ap.parse_args()
    if args.configs:
        CONFIGS = json.loads(args.configs)
    main(args)
