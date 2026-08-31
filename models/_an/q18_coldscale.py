"""Q18: is the cold prior mis-SCALED, and does the correction survive clause (c)?

NEXT-STEPS 6 closed this in one sentence: "optimal linear shrinkage buys only
-0.011 on cold RMSLE (slope of truth on prior 0.906, best w ~= 0.80), so the
level scale is close to right." But -0.011 is a COLD-row delta, and the -0.0100
cold delta is exactly what shipped as #8. So the number that dismissed this is
bigger than the number that justified an upload. Re-open and measure properly.

Two questions, in order:
  1. w*  -- the optimal shrink of the prior toward its own mean, per cutoff.
  2. clause (c) -- does w* depend on HISTORY LENGTH? The real cutoff has 455
     days; the folds have 150-364. If w* trends with history length, the real
     cutoff extrapolates past every measured point and this is #7 / --cold-seas
     all over again. If w* is flat, the extrapolation is on an axis the effect
     does not live on, and (c) is satisfied the way --boundary's was.

Model-free throughout: no model is trained, the prior is the shipped one, and
every cold meter is scored out-of-sample on the 122 days after its cutoff.
"""
import sys
sys.path.insert(0, "/home/sarpowsky/Development/Projects/GDZ-DATATHON/src")
import numpy as np, pandas as pd
import data as D, features as F, metrics as M, train as T
from config import DATE, TARGET, ID

CUTS = ["2025-05-31", "2025-06-30", "2025-07-31", "2025-08-31", "2025-09-30",
        "2025-10-31", "2025-11-30", "2025-12-31"]

tr = D.load_train()
first = tr.groupby(ID, observed=True)[DATE].min()
START = tr[DATE].min()

rows = []
for cs in CUTS:
    cut = pd.Timestamp(cs)
    end = cut + pd.Timedelta(days=122)
    hist = tr[tr[DATE] <= cut]
    val = tr[(tr[DATE] > cut) & (tr[DATE] <= end)]
    cold_m = set(first[first > cut].index)
    v = val[val.tanim.isin(cold_m)].copy()
    if v.tanim.nunique() < 100:
        continue
    v["l"] = np.log1p(v[TARGET].clip(lower=0))
    X = F.build(hist, v, cut)
    y = v[TARGET].to_numpy()
    base_log = T.cold_prior_log(X, 1.0)

    # per-meter: truth vs prior (level channel only -- collapse the window)
    pm = pd.DataFrame({ID: v[ID].to_numpy(), "truth": v["l"].to_numpy(),
                       "prior": base_log}).groupby(ID, observed=True).mean()
    t, p = pm.truth.to_numpy(), pm.prior.to_numpy()
    mu = p.mean()
    slope = np.polyfit(p, t, 1)[0]
    # optimal shrink toward the prior's own mean, on the LEVEL channel
    d = p - mu
    w = float((d @ (t - mu)) / (d @ d))
    # score the full row set at w=1 and at w*, keeping the seasonal term intact
    adj = pd.Series((w - 1.0) * (p - mu), index=pm.index)
    shr_log = base_log + v[ID].map(adj).to_numpy()
    r = dict(cutoff=cs, hist_days=int((cut - START).days), meters=len(pm),
             rows=len(v), slope=slope, w=w,
             sd_prior=float(p.std()), sd_truth=float(t.std()),
             base=M.rmsle(y, T.to_raw(base_log)),
             shrunk=M.rmsle(y, T.to_raw(shr_log)))
    r["delta"] = r["shrunk"] - r["base"]
    rows.append(r)
    print(f"  {cs}  hist {r['hist_days']:3d}d  {r['meters']:5,d} cold  "
          f"slope {slope:+.3f}  w* {w:.3f}  sd(prior) {r['sd_prior']:.3f} "
          f"sd(truth) {r['sd_truth']:.3f}  base {r['base']:.4f} -> {r['shrunk']:.4f} "
          f"({r['delta']:+.4f})", flush=True)

df = pd.DataFrame(rows)
print("\n=== clause (c): does w* depend on history length? ===")
c = np.corrcoef(df.hist_days, df.w)[0, 1]
b = np.polyfit(df.hist_days, df.w, 1)
print(f"  corr(hist_days, w*) = {c:+.3f}")
print(f"  w* ~ {b[1]:.3f} {b[0]:+.5f} * hist_days   -> at the REAL cutoff "
      f"(455d): w* = {b[1] + b[0]*455:.3f}")
print(f"  measured range of w*: {df.w.min():.3f} .. {df.w.max():.3f}  "
      f"(sd {df.w.std():.3f})")
print(f"  folds span {df.hist_days.min()}-{df.hist_days.max()} days; "
      f"the real cutoff is 455 -- OUTSIDE by "
      f"{455 - df.hist_days.max()} days")
print(f"\nmean cold delta from shrinking: {df.delta.mean():+.4f}  "
      f"wins {int((df.delta < 0).sum())}/{len(df)}")
df.to_csv("/home/sarpowsky/Development/Projects/GDZ-DATATHON/models/_an/q18_results.csv", index=False)
