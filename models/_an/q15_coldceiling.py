"""Q15: how much headroom does ANY cold LEVEL estimator have left?

6b showed no available column moves cold R2 past ~0.17. That is a statement
about the columns we have. This is the complementary statement, and it is the
one that decides whether to keep spending: give an ORACLE the answer and see
how much of the 1.90 cold RMSLE it actually buys back.

  prior            what ships now
  oracle level     each cold meter's own true mean log level over the window
                   -- the ceiling for ANY per-meter level estimator
  oracle + month   ... plus its own true per-month deviation
  oracle daily     its own true daily value (RMSLE 0 by construction; the row
                   is here only to name what is unreachable)

The gap prior -> oracle level is the entire prize for cold-start level work.
Measured out-of-sample at five cutoffs, the same harness 6b used.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D, features as F, metrics as M, train as T
from config import DATE, TARGET

tr = D.load_train()
first = tr.groupby("tanim", observed=True)[DATE].min()

CUTS = ["2025-08-31", "2025-09-30", "2025-10-31", "2025-11-30", "2025-12-31"]
rows = []
for cs in CUTS:
    cut = pd.Timestamp(cs)
    end = cut + pd.Timedelta(days=122)
    hist = tr[tr[DATE] <= cut]
    val = tr[(tr[DATE] > cut) & (tr[DATE] <= end)]
    cold_m = set(first[first > cut].index)
    v = val[val.tanim.isin(cold_m)].copy()
    if not len(v):
        continue
    v["l"] = np.log1p(v[TARGET].clip(lower=0))
    X = F.build(hist, v, cut)
    y = v[TARGET].to_numpy()

    prior = T.to_raw(T.cold_prior_log(X, 1.0))
    own = v.groupby("tanim", observed=True)["l"].transform("mean")
    om = v.groupby(["tanim", v[DATE].dt.month], observed=True)["l"].transform("mean")
    lvl = X["lvl_est"].to_numpy()

    r = dict(cutoff=cs, meters=v.tanim.nunique(), rows=len(v),
             prior=M.rmsle(y, prior),
             lvl_est=M.rmsle(y, T.to_raw(lvl)),
             oracle_level=M.rmsle(y, T.to_raw(own.to_numpy())),
             oracle_month=M.rmsle(y, T.to_raw(om.to_numpy())))
    rows.append(r)
    print(f"  {cs}  {r['meters']:5,d} cold meters / {r['rows']:7,d} rows | "
          f"prior {r['prior']:.4f}  lvl_est {r['lvl_est']:.4f}  "
          f"ORACLE level {r['oracle_level']:.4f}  +month {r['oracle_month']:.4f}",
          flush=True)

df = pd.DataFrame(rows)
print("\n=== means over five cutoffs ===")
m = df[["prior", "lvl_est", "oracle_level", "oracle_month"]].mean()
print(m.round(4).to_string())
print(f"\nheadroom for ANY level estimator : {m['oracle_level'] - m['prior']:+.4f} "
      f"({(m['prior']-m['oracle_level'])/m['prior']:.1%} of the prior's cold RMSLE)")
print(f"headroom for level + own month   : {m['oracle_month'] - m['prior']:+.4f}")
print(f"IRREDUCIBLE (day-to-day, within meter-month): {m['oracle_month']:.4f}")
