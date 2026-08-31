"""Q20: how much of a WARM meter's level drift is reachable from the cutoff?

q19: between its history mean and its horizon mean, a warm meter's log level
moves with sd ~0.88 (mean ~0, so it is dispersion, not bias), and only ~12% of
warm squared error is within-meter-month daily noise. A per-meter level oracle
on warm rows is worth roughly -0.075 on the board -- 30 sigma. So warm is not
closed by being "only a quarter of the error"; it is closed only if the drift
is unpredictable.

This measures that directly and out-of-sample. Predictors are all frozen at the
cutoff and are the ones the model already holds (trend, recency, coverage,
rating, age). Fit leave-one-cutoff-out, so no cutoff ever scores its own fit.

Restricted to meters with real history and real horizon coverage, because a
thin history mean and a truncated horizon mean manufacture drift that is
measurement noise rather than movement.
"""
import sys
sys.path.insert(0, "/home/sarpowsky/Development/Projects/GDZ-DATATHON/src")
import numpy as np, pandas as pd
import data as D
from config import DATE, TARGET, ID

CUTS = ["2025-06-30", "2025-07-31", "2025-08-31", "2025-09-30", "2025-10-31",
        "2025-11-30"]
MIN_HIST, MIN_HOR = 120, 60

tr = D.load_train()
tr["l"] = np.log1p(tr[TARGET].clip(lower=0))
first = tr.groupby(ID, observed=True)[DATE].min()

frames = []
for cs in CUTS:
    cut = pd.Timestamp(cs); end = cut + pd.Timedelta(days=122)
    h = tr[tr[DATE] <= cut]
    v = tr[(tr[DATE] > cut) & (tr[DATE] <= end)]
    g = h.groupby(ID, observed=True)
    per = pd.DataFrame({
        "lt": g["l"].mean(), "n": g["l"].size(),
        "first": g[DATE].min(), "last": g[DATE].max(),
        "guc": g["guc"].first(), "zf": g[TARGET].apply(lambda s: (s == 0).mean()),
    })
    for w, nm in ((28, "m28"), (91, "m91"), (365, "m365")):
        sub = h[h[DATE] > cut - pd.Timedelta(days=w)]
        per[nm] = sub.groupby(ID, observed=True)["l"].mean()
    vg = v.groupby(ID, observed=True)
    per["own"] = vg["l"].mean(); per["nhor"] = vg["l"].size()
    per["age"] = (cut - per["first"]).dt.days
    per["stale"] = (cut - per["last"]).dt.days
    per = per[(per.age >= MIN_HIST) & (per.nhor >= MIN_HOR) & per.own.notna()]
    per["drift"] = per["own"] - per["lt"]
    per["t91"] = per["m91"] - per["m365"]; per["t28"] = per["m28"] - per["m365"]
    per["cov"] = per["n"] / per["age"].clip(lower=1)
    per["lguc"] = np.log1p(per["guc"]); per["cutoff"] = cs
    frames.append(per.reset_index())

df = pd.concat(frames, ignore_index=True)
X = ["t91", "t28", "cov", "lguc", "stale", "zf"]
df = df.dropna(subset=X + ["drift"])
print(f"{len(df):,} meter-cutoff rows over {df.cutoff.nunique()} cutoffs\n")
print("drift sd by cutoff (restricted to well-observed meters):")
for cs, g in df.groupby("cutoff"):
    print(f"  {cs}  n={len(g):5,d}  mean {g.drift.mean():+.3f}  sd {g.drift.std():.3f}")

print("\nmarginal corr(drift, predictor), pooled:")
for c in X:
    print(f"  {c:6s} {df.drift.corr(df[c]):+.3f}")

print("\nleave-one-cutoff-out OLS R^2 on drift:")
r2s = []
for cs in df.cutoff.unique():
    trn = df[df.cutoff != cs]; tst = df[df.cutoff == cs]
    A = np.column_stack([np.ones(len(trn))] + [trn[c].to_numpy() for c in X])
    B = np.column_stack([np.ones(len(tst))] + [tst[c].to_numpy() for c in X])
    beta = np.linalg.lstsq(A, trn.drift.to_numpy(), rcond=None)[0]
    p = B @ beta; y = tst.drift.to_numpy()
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    r2s.append(r2)
    print(f"  held out {cs}:  R^2 = {r2:+.4f}   (sd {y.std():.3f} -> "
          f"{np.sqrt(((y-p)**2).mean()):.3f})")
print(f"\n  mean out-of-sample drift R^2 = {np.mean(r2s):+.4f}")
print(f"  => warm level error scales by sqrt(1-R2) = "
      f"{np.sqrt(max(1-np.mean(r2s),0)):.3f}")
df.to_csv("/home/sarpowsky/Development/Projects/GDZ-DATATHON/models/_an/q20_results.csv", index=False)
