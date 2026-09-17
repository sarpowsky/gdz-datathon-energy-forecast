"""Q22: WHERE in the target distribution does the squared log error live?

Every decomposition on record splits the error by meter (cold vs warm) or by
component (level vs month vs day). None splits it by the MAGNITUDE of the
actual. RMSLE is brutal on small actuals -- an actual of 0 predicted at 1,000
costs log(1001)^2 = 47.7, while a 100,000 predicted at 200,000 costs 0.48. If
the error concentrates on near-zero actuals, this is partly a zero/low-value
CLASSIFICATION problem wearing a regression's clothes, and nobody has asked.

Model-free: scores the shipped estimators (naive level, and the cold prior for
cold rows) rather than training anything.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D, features as F, train as T
from config import DATE, TARGET, ID

tr = D.load_train()
print(f"train zeros: {(tr[TARGET] == 0).mean():.3%}   "
      f"<=1: {(tr[TARGET] <= 1).mean():.3%}   <=10: {(tr[TARGET] <= 10).mean():.3%}")
first = tr.groupby(ID, observed=True)[DATE].min()

CUTS = ["2025-07-31", "2025-09-30", "2025-11-30"]
BINS = [-0.1, 0.5, 10, 100, 1000, 10000, 1e12]
LAB = ["= 0", "1-10", "10-100", "100-1k", "1k-10k", ">10k"]
acc = []
for cs in CUTS:
    cut = pd.Timestamp(cs); end = cut + pd.Timedelta(days=122)
    hist = tr[tr[DATE] <= cut]
    val = tr[(tr[DATE] > cut) & (tr[DATE] <= end)].copy()
    X = F.build(hist, val, cut)
    val["is_cold"] = (~val[ID].isin(set(first[first <= cut].index))).to_numpy()
    val["l"] = np.log1p(val[TARGET].clip(lower=0))
    # shipped cold estimator for cold rows; own-history level+seasonal for warm
    prior = T.cold_prior_log(X, lam=1.0)
    warm_lvl = (X["lvl_est"].to_numpy(dtype=float)
                + X["seas_dev"].fillna(0).to_numpy(dtype=float))
    pred = np.where(val["is_cold"].to_numpy(), prior, warm_lvl)
    val["se"] = (val["l"].to_numpy() - pred) ** 2
    val["bin"] = pd.cut(val[TARGET], BINS, labels=LAB)
    acc.append(val[["bin", "se", "is_cold", TARGET]])

A = pd.concat(acc)
tot = A["se"].sum()
g = A.groupby("bin", observed=True).agg(rows=("se", "size"), sse=("se", "sum"),
                                        mse=("se", "mean"))
g["row_share"] = g["rows"] / len(A)
g["err_share"] = g["sse"] / tot
g["rmsle_in_bin"] = np.sqrt(g["mse"])
print("\n=== squared log error by MAGNITUDE of the actual (3 cutoffs pooled) ===")
print(g[["rows", "row_share", "err_share", "rmsle_in_bin"]]
      .to_string(float_format=lambda v: f"{v:.4f}"))

print("\n=== same split, cold rows only ===")
C = A[A.is_cold]
gc = C.groupby("bin", observed=True).agg(rows=("se", "size"), sse=("se", "sum"))
gc["row_share"] = gc["rows"] / len(C); gc["err_share"] = gc["sse"] / C["se"].sum()
print(gc[["rows", "row_share", "err_share"]].to_string(float_format=lambda v: f"{v:.4f}"))

print("\n=== same split, warm rows only ===")
W = A[~A.is_cold]
gw = W.groupby("bin", observed=True).agg(rows=("se", "size"), sse=("se", "sum"))
gw["row_share"] = gw["rows"] / len(W); gw["err_share"] = gw["sse"] / W["se"].sum()
print(gw[["rows", "row_share", "err_share"]].to_string(float_format=lambda v: f"{v:.4f}"))
