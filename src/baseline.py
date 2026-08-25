"""Naive reference: per-meter log level + seasonal deviation, no learning.

Any model must beat this. It is also the safest fallback submission.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D
import features as F
import metrics as M
from config import DATE, SUBS, TARGET, TRAIN_END
from validation import make_folds


def main(write=False):
    tr = D.load_train()
    for name, cut, hist, valid in make_folds(tr):
        X = F.build(hist, valid, cut)
        pred = np.clip(np.expm1(X["naive_log"]), 0, None)
        print(f"[{name}] " + "  ".join(f"{k}={v:.4f}"
                                       for k, v in M.report(X[TARGET].values, pred).items()))
    if write:
        te = D.load_test()
        X = F.build(tr, te, pd.Timestamp(TRAIN_END))
        pred = np.clip(np.expm1(X["naive_log"]), 0, None)
        out = SUBS / "sub_naive.csv"
        sub = D.load_sample_submission()[["id"]].merge(
            pd.DataFrame({"id": X["id"].astype(str), TARGET: pred}), on="id", how="left")
        sub[TARGET] = sub[TARGET].fillna(0)
        sub.to_csv(out, index=False)
        print("wrote", out)


if __name__ == "__main__":
    main(write="--write" in sys.argv)
