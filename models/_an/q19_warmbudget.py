"""Q19: the warm error has never been decomposed. Cold was (q15); warm was not.

Every closure on record prices cold start, on the grounds that it is 60-70% of
squared error. The complement was never audited. Back it out of the board:
with cold ~1.90 on 22.2% of rows and a board of 1.042, warm RMSLE on the real
test is ~0.60, and a PERFECT warm model would move the board 1.042 -> 0.895.
That is 59 sigma. So "warm is only a quarter of the error" is not by itself a
reason to stop looking; the question is how much of that quarter is reachable.

Same oracle ladder q15 ran for cold, on WARM meters (>=1 day of history):

  hist mean      the meter's own mean log level from history alone
  + seasonal     ... plus the district x month index (what naive_log is)
  ORACLE level   its own TRUE mean over the horizon  -> prices LEVEL DRIFT
  + own month    ... plus its own true monthly deviation -> prices SHAPE
  daily          0 by construction; the rest is within-meter-month noise

Model-free: no model is trained. The gaps name what any model could win.
"""
import sys
sys.path.insert(0, "/home/sarpowsky/Development/Projects/GDZ-DATATHON/src")
import numpy as np, pandas as pd
import data as D, features as F, metrics as M, train as T
from config import DATE, TARGET, ID

CUTS = ["2025-07-31", "2025-08-31", "2025-09-30", "2025-10-31", "2025-11-30"]
tr = D.load_train()
first = tr.groupby(ID, observed=True)[DATE].min()

rows = []
for cs in CUTS:
    cut = pd.Timestamp(cs); end = cut + pd.Timedelta(days=122)
    hist = tr[tr[DATE] <= cut]
    val = tr[(tr[DATE] > cut) & (tr[DATE] <= end)]
    warm_m = set(first[first <= cut].index)
    v = val[val.tanim.isin(warm_m)].copy()
    if not len(v):
        continue
    v["l"] = np.log1p(v[TARGET].clip(lower=0))
    X = F.build(hist, v, cut)
    y = v[TARGET].to_numpy()

    hl = np.log1p(hist[TARGET].clip(lower=0))
    hmean = hist.assign(l=hl).groupby(ID, observed=True)["l"].mean()
    base = v[ID].map(hmean).to_numpy()
    seas = X["seas_dev"].to_numpy() if "seas_dev" in X else np.zeros(len(v))
    own = v.groupby(ID, observed=True)["l"].transform("mean").to_numpy()
    ownm = v.groupby([ID, v[DATE].dt.month], observed=True)["l"].transform("mean").to_numpy()

    r = dict(cutoff=cs, meters=v.tanim.nunique(), rows=len(v),
             hist_mean=M.rmsle(y, T.to_raw(base)),
             hist_seas=M.rmsle(y, T.to_raw(base + seas)),
             oracle_level=M.rmsle(y, T.to_raw(own)),
             oracle_month=M.rmsle(y, T.to_raw(ownm)))
    # how far does a warm meter's level actually move between history and horizon?
    per = pd.DataFrame({ID: v[ID].to_numpy(), "own": own, "hbase": base}).groupby(ID).first()
    r["drift_sd"] = float((per["own"] - per["hbase"]).std())
    r["drift_mean"] = float((per["own"] - per["hbase"]).mean())
    rows.append(r)
    print(f"  {cs}  {r['meters']:5,d} warm  hist {r['hist_mean']:.4f}  "
          f"+seas {r['hist_seas']:.4f}  ORACLE lvl {r['oracle_level']:.4f}  "
          f"+month {r['oracle_month']:.4f}  | drift {r['drift_mean']:+.3f}"
          f" +- {r['drift_sd']:.3f}", flush=True)

df = pd.DataFrame(rows)
m = df[["hist_mean", "hist_seas", "oracle_level", "oracle_month"]].mean()
print("\n=== mean over cutoffs: the WARM oracle ladder ===")
for c in ["hist_mean", "hist_seas", "oracle_level", "oracle_month"]:
    print(f"  {c:14s} {m[c]:.4f}")
print(f"\n  level drift is worth      {m['oracle_level']-m['hist_seas']:+.4f} "
      f"(hist+seas -> oracle level)")
print(f"  monthly shape is worth    {m['oracle_month']-m['oracle_level']:+.4f}")
print(f"  irreducible daily noise    {m['oracle_month']:.4f} RMSLE")
sq = m['oracle_month']**2 / m['hist_seas']**2
print(f"\n  share of warm SQUARED error that is within-meter-month noise: {sq:.1%}")
print(f"  mean warm level drift: {df.drift_mean.mean():+.3f} +- {df.drift_sd.mean():.3f} log units")
df.to_csv("/home/sarpowsky/Development/Projects/GDZ-DATATHON/models/_an/q19_results.csv", index=False)
