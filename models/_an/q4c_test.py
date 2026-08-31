"""Q4c: close Q4 on the real test frame. The user's 422 warm meters stale 181+
days carrying 33,634 rows -- what are they, and what do we predict for them?"""
import sys
sys.path.insert(0, "/home/sarpowsky/Development/Projects/GDZ-DATATHON/models/_an")
import numpy as np, pandas as pd
import harness as H, data as D
from config import DATE, ID, TARGET

tr, te = H.train(), D.load_test()
sub = pd.read_csv("/home/sarpowsky/Development/Projects/GDZ-DATATHON/"
                  "submissions/sub_lgb_actprior.csv")
te = te.assign(id=D.make_id(te)).merge(sub, on="id", how="left")
te["plog"] = np.log1p(te[TARGET])
cut = pd.Timestamp("2026-03-31")
g = tr.groupby(ID, observed=True)
zf = g[TARGET].apply(lambda s: float((s == 0).mean()))
lvl = g[H.LOG].mean()
te["zfrac"] = te[ID].map(zf); te["stale"] = te[ID].map((cut - g[DATE].max()).dt.days)
te["lvl"] = te[ID].map(lvl)
w = te[te.zfrac.notna()]
print("=== warm test rows by staleness x whether history has real consumption ===")
w = w.assign(sbin=pd.cut(w.stale, [-1, 0, 60, 120, 180, 270, 10**6],
                         labels=["0", "1-60", "61-120", "121-180", "181-270", "271+"]),
             clean=np.where(w.zfrac > 0.999, "all-zero history", "has consumption"))
t = w.groupby(["clean", "sbin"], observed=True).agg(
    rows=("plog", "size"), meters=(ID, "nunique"),
    own_lvl=("lvl", "mean"), predicted=("plog", "mean"))
t["pred_minus_own"] = t.predicted - t.own_lvl
print(t.round(3).to_string())
print(f"\nwarm meters stale >=181d: "
      f"{w[w.stale>=181][ID].nunique()} meters, {len(w[w.stale>=181]):,} rows "
      f"({len(w[w.stale>=181])/len(te):.2%} of test)")
d = w[(w.stale >= 181) & (w.zfrac <= 0.999)]
print(f"  of which WITH real consumption history: {d[ID].nunique()} meters, "
      f"{len(d):,} rows -- these are the ones Q4 asks about")
print(f"  we predict mean log {d.plog.mean():.3f} against their own history mean "
      f"{d.lvl.mean():.3f} (shift {d.plog.mean()-d.lvl.mean():+.3f})")
