"""Q23: the cold prior's dominant failure is ZERO-ness, not smooth level.

q22: rows with actual == 0 are 6.5% of cold rows and 68.4% of cold squared
error. RMSLE punishes a zero predicted at the group level by log(1+lvl)^2,
which at a typical cold level of ~6.4 log units is ~41 per row.

The RMSLE-optimal constant for a meter is E[log1p(y)] = (1-p)*E[log1p(y)|y>0],
where p is its zero rate. So the question is narrow and answerable: is a cold
meter's ZERO RATE predictable from what we hold at the cutoff -- guc, tanim
prefix, district, commissioning date, days since commissioning -- beyond what
the group mean already encodes?

Model-free, out-of-sample, five cutoffs. Nothing is trained.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D
from config import DATE, TARGET, ID

tr = D.load_train()
tr["z"] = (tr[TARGET] <= 0).astype(float)
tr["l"] = np.log1p(tr[TARGET].clip(lower=0))
first = tr.groupby(ID, observed=True)[DATE].min()
meta = tr.groupby(ID, observed=True).agg(guc=("guc", "first"), ilce=("ilce", "first"))

CUTS = ["2025-07-31", "2025-08-31", "2025-09-30", "2025-10-31", "2025-11-30"]
per = []
for cs in CUTS:
    cut = pd.Timestamp(cs); end = cut + pd.Timedelta(days=122)
    cold = set(first[(first > cut) & (first <= end)].index)
    v = tr[(tr[DATE] > cut) & (tr[DATE] <= end) & tr[ID].isin(cold)].copy()
    if not len(v):
        continue
    v["age"] = (v[DATE] - v[ID].map(first)).dt.days
    g = v.groupby(ID, observed=True).agg(zrate=("z", "mean"), n=("z", "size"),
                                         mean_l=("l", "mean"))
    g["cutoff"] = cs
    per.append(g.reset_index())
    if cs == CUTS[-1]:
        print("=== P(zero) by DAYS SINCE COMMISSIONING (last cutoff) ===")
        b = pd.cut(v["age"], [-1, 0, 3, 7, 14, 30, 60, 200],
                   labels=["0", "1-3", "4-7", "8-14", "15-30", "31-60", "61+"])
        print(v.groupby(b, observed=True)["z"].agg(["mean", "size"])
              .to_string(float_format=lambda x: f"{x:.4f}"))

P = pd.concat(per)
P = P[P.n >= 30].merge(meta, left_on=ID, right_index=True, how="left")
P["lguc"] = np.log1p(P["guc"].astype(float))
P["p6"] = P[ID].astype(str).str.slice(0, 6)
print(f"\n{len(P):,} cold meter-cutoffs.  zero-rate distribution:")
print(P["zrate"].describe(percentiles=[.1, .25, .5, .75, .9, .95]).to_string())
print(f"meters with zrate == 0 : {(P.zrate == 0).mean():.3%}")
print(f"meters with zrate > 0.5: {(P.zrate > 0.5).mean():.3%}")
print(f"corr(zrate, mean_l) = {P.zrate.corr(P.mean_l):+.3f}")

def loco_r2(P, cols):
    """Leave-one-cutoff-out OLS on the meter's zero rate."""
    out = []
    for c in sorted(P.cutoff.unique()):
        trn, te = P[P.cutoff != c], P[P.cutoff == c]
        X = np.c_[np.ones(len(trn)), trn[cols].values]
        b = np.linalg.lstsq(X, trn["zrate"].values, rcond=None)[0]
        yt = te["zrate"].values
        pr = np.c_[np.ones(len(te)), te[cols].values] @ b
        out.append(1 - ((yt - pr) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
    return np.mean(out), out

print("\n=== out-of-sample R2 on a cold meter's ZERO RATE (leave-one-cutoff-out) ===")
for name, cols in [("log1p(guc)", ["lguc"])]:
    m, o = loco_r2(P, cols)
    print(f"  {name:24s} mean R2 = {m:+.4f}   per cutoff {[round(x,3) for x in o]}")

# district and p6 as target-encoded group means, fitted out-of-cutoff
for key in ["ilce", "p6"]:
    out = []
    for c in sorted(P.cutoff.unique()):
        trn, te = P[P.cutoff != c], P[P.cutoff == c]
        enc = trn.groupby(key, observed=True)["zrate"].mean()
        pr = te[key].map(enc).fillna(trn["zrate"].mean()).values
        yt = te["zrate"].values
        out.append(1 - ((yt - pr) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
    print(f"  {key + ' group mean':24s} mean R2 = {np.mean(out):+.4f}   "
          f"per cutoff {[round(x,3) for x in out]}")
