"""Sweep the log-space blend weight between the fitted model and a partner.

The fold table says the model and the naive win in different places: the model
on level-stable windows (dec_mar, aug_sep), the naive on the seasonal
transition (sep_dec) that most resembles the real Apr-Jul horizon. A convex
combination in log space,

    pred_log = alpha * model_log + (1 - alpha) * partner_log,

is the cheapest way to buy the partner's seasonal robustness without giving up
the model's level accuracy. This script measures RMSLE across alpha on each
fold for three partners:

  naive     -- level + month deviation (features.naive_log)
  naive_wx  -- the same, weather-corrected (features.naive_log_wx)
  margin    -- the residual-boosted model (train.py --base-margin naive),
               i.e. a learned correction on top of the naive

so the ensemble choice is read off a table instead of argued about.

Usage:
  .venv/bin/python src/blend_sweep.py            # all folds, tag 'feats'
"""
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as D
import features as F
import metrics as M
import train as T
from config import MODELS, TARGET
from validation import make_folds

ALPHAS = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def _predict(name, tag, Xva, add_naive=False):
    path = MODELS / f"lgb_{name}_{tag}.txt"
    if not path.exists():
        return None
    model = lgb.Booster(model_file=str(path))
    # No category re-alignment needed: the model file carries LightGBM's
    # pandas_categorical mapping and predict() re-maps by value.
    p = model.predict(Xva[model.feature_name()],
                      num_iteration=model.best_iteration)
    return p + Xva["naive_log"].to_numpy() if add_naive else p


def main(args):
    tr = D.load_train()
    out = {}
    for name, cut, hist, valid in make_folds(tr):
        if args.fold and name != args.fold:
            continue
        Xva = F.build(hist, valid, cut)
        pred_log = _predict(name, args.tag, Xva)
        if pred_log is None:
            print(f"[{name}] no model for tag {args.tag} -- skipped")
            continue
        partners = {
            "naive": Xva["naive_log"].to_numpy(),
            "naive_wx": Xva["naive_log_wx"].to_numpy(),
        }
        pm = _predict(name, args.margin_tag, Xva, add_naive=True)
        if pm is not None:
            partners["margin"] = pm
        truth = Xva[TARGET].values
        cold = Xva["is_cold"].values == 1

        rows = []
        for pname, plog in partners.items():
            for a in ALPHAS:
                mix = a * pred_log + (1 - a) * plog
                rows.append({"partner": pname, "alpha": a,
                             "rmsle": M.rmsle(truth, T.to_raw(mix)),
                             "rmsle_cold": M.rmsle(truth[cold], T.to_raw(mix[cold]))})
        t = pd.DataFrame(rows)
        piv = t.pivot(index="alpha", columns="partner", values="rmsle")
        print(f"\n[{name}] RMSLE by blend weight (alpha=1 is the pure model)")
        print(piv.round(4).to_string())
        best = t.loc[t["rmsle"].idxmin()]
        print(f"best: partner={best['partner']} alpha={best['alpha']} "
              f"rmsle={best['rmsle']:.4f}")
        out[name] = rows

    p = MODELS / f"blend_sweep_{args.tag}.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="feats", help="model to blend FROM")
    ap.add_argument("--margin-tag", default="margin",
                    help="tag of the residual-boosted partner model")
    ap.add_argument("--fold", default=None)
    main(ap.parse_args())
