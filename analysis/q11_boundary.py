"""Q11: BOUNDARY_SHIFT is three hardcoded constants. Re-derive them from
history at each cutoff and see whether the value moves at the real cutoff."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import harness as H, data as D
from config import DATE, ID, TARGET

tr, te = H.train(), D.load_test()
SHIP = {"start": -0.622, "end": -0.993, "solo": -1.813}


def derive(hist):
    """Classify every row of `hist` as run start / end / solo / interior and
    measure the deviation from the meter's own interior mean. Frame-edge runs
    are censored (the meter may continue), exactly as train.boundary_shift."""
    f = hist[[ID, DATE, H.LOG]].sort_values([ID, DATE]).copy()
    prv = f.groupby(ID, observed=True)[DATE].shift(1)
    nxt = f.groupby(ID, observed=True)[DATE].shift(-1)
    lo, hi = f[DATE].min(), f[DATE].max()
    start = (prv.isna() | ((f[DATE] - prv).dt.days > 1)) & (f[DATE] != lo)
    end = (nxt.isna() | ((nxt - f[DATE]).dt.days > 1)) & (f[DATE] != hi)
    f["kind"] = np.where(start & end, "solo",
                np.where(start, "start", np.where(end, "end", "interior")))
    base = (f[f.kind == "interior"].groupby(ID, observed=True)[H.LOG]
            .mean().rename("_b"))
    f = f.merge(base, on=ID, how="left").dropna(subset=["_b"])
    f["dev"] = f[H.LOG] - f["_b"]
    g = f.groupby("kind")["dev"].agg(["size", "mean", "median",
                                      lambda s: s.sem()])
    g.columns = ["n", "mean", "median", "sem"]
    return g


print("=== BOUNDARY_SHIFT re-derived from history available at each cutoff ===")
rows = []
for c in H.CUTOFFS + ["2026-03-31"]:
    hist = tr[tr[DATE] <= pd.Timestamp(c)]
    g = derive(hist)
    rows.append(dict(cutoff=c,
                     **{f"{k}_n": int(g.loc[k, "n"]) for k in ["start", "end", "solo"] if k in g.index},
                     **{k: round(float(g.loc[k, "mean"]), 3) for k in ["start", "end", "solo"] if k in g.index}))
r = pd.DataFrame(rows)
print(r.to_string(index=False))
print(f"\nshipped constants: {SHIP}")

print("\n=== full-history estimates with standard errors (real cutoff) ===")
g = derive(tr)
print(g.round(4).to_string())
print("\n  95% CI on each mean:")
for k in ["start", "end", "solo"]:
    if k in g.index:
        m, s = g.loc[k, "mean"], g.loc[k, "sem"]
        print(f"    {k:7s} {m:+.3f}  [{m-1.96*s:+.3f}, {m+1.96*s:+.3f}]   "
              f"shipped {SHIP[k]:+.3f}  "
              f"{'INSIDE' if abs(m-SHIP[k]) < 1.96*s else 'OUTSIDE'}")

# what would the re-derived constants change on the test frame?
import train as T
print("\n=== effect on the test frame ===")
sh = T.boundary_shift(te, tr)
n = (sh != 0).sum()
print(f"  rows shifted: {n:,} ({n/len(te):.3%})")
for k, v in [("start", -0.622), ("end", -0.993), ("solo", -1.813)]:
    cnt = int((np.isclose(sh, v)).sum())
    new = float(g.loc[k, "mean"]) if k in g.index else v
    print(f"    {k:7s} n={cnt:5,d}  shipped {v:+.3f} -> re-derived {new:+.3f} "
          f"(diff {new-v:+.3f})")
tot = 714688 * 1.04236 ** 2
d_sse = 0.0
for k, v in [("start", -0.622), ("end", -0.993), ("solo", -1.813)]:
    cnt = int((np.isclose(sh, v)).sum())
    new = float(g.loc[k, "mean"]) if k in g.index else v
    d_sse += cnt * ((new - v) ** 2 + 2 * (new - v) * 0.0)
print(f"\n  pure re-derivation moves at most {np.sqrt((tot+d_sse)/714688)-1.04236:+.5f} "
      f"(and that is an upper bound, taken as if the shift were pure error)")
