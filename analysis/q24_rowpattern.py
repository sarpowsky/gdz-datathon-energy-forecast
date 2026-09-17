"""Q24: does the TEST FRAME's own row pattern predict a cold meter's zero-ness?

q23: a cold meter is bimodal -- 91.8% never read zero, 6.8% almost always do,
and zero-rate correlates -0.809 with mean log level, so the prior already
exploits most of it via p6 (R2 0.157 vs the level cap 0.174).

What the prior does NOT use is the frame itself. `tanim`, `tarih` and row
EXISTENCE are given for every test row, so anything keyed on them is legal
(check_leakage group 6 already asserts row existence is an input). Question:
does a meter's row pattern -- how many days it appears, whether its days are
contiguous, whether it stops early -- separate the dead meters from the live?
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D
from config import DATE, TARGET, ID

tr = D.load_train()
tr["z"] = (tr[TARGET] <= 0).astype(float)
first = tr.groupby(ID, observed=True)[DATE].min()

rows = []
for cs in ["2025-07-31", "2025-09-30", "2025-11-30"]:
    cut = pd.Timestamp(cs); end = cut + pd.Timedelta(days=122)
    cold = set(first[(first > cut) & (first <= end)].index)
    v = tr[(tr[DATE] > cut) & (tr[DATE] <= end) & tr[ID].isin(cold)]
    if not len(v):
        continue
    g = v.groupby(ID, observed=True).agg(
        zrate=("z", "mean"), n=("z", "size"),
        d0=(DATE, "min"), d1=(DATE, "max"))
    g["span"] = (g.d1 - g.d0).dt.days + 1
    g["density"] = g.n / g.span                 # gaps inside the run
    g["tail_gap"] = (end - g.d1).dt.days        # stops before the horizon ends
    g["cutoff"] = cs
    rows.append(g.reset_index())

P = pd.concat(rows)
P = P[P.n >= 30]
print(f"{len(P):,} cold meter-cutoffs (n>=30)\n")
print("=== correlation with the meter's zero rate ===")
for c in ["n", "span", "density", "tail_gap"]:
    print(f"  {c:10s} corr = {P[c].corr(P.zrate):+.3f}")

print("\n=== zero rate by row DENSITY inside the run ===")
b = pd.cut(P.density, [0, 0.90, 0.99, 0.999, 1.0001],
           labels=["<0.90", "0.90-0.99", "0.99-1.0", "= 1.0 (no gaps)"])
print(P.groupby(b, observed=True)["zrate"].agg(["mean", "size"])
      .to_string(float_format=lambda x: f"{x:.4f}"))

print("\n=== zero rate by TAIL GAP (days between last row and horizon end) ===")
b = pd.cut(P.tail_gap, [-1, 0, 7, 30, 400], labels=["0", "1-7", "8-30", "31+"])
print(P.groupby(b, observed=True)["zrate"].agg(["mean", "size"])
      .to_string(float_format=lambda x: f"{x:.4f}"))

print("\n=== leave-one-cutoff-out R2 on zero rate, frame features only ===")
cols = ["density", "tail_gap", "n"]
out = []
for c in sorted(P.cutoff.unique()):
    trn, te = P[P.cutoff != c], P[P.cutoff == c]
    X = np.c_[np.ones(len(trn)), trn[cols].values]
    b_ = np.linalg.lstsq(X, trn.zrate.values, rcond=None)[0]
    yt = te.zrate.values
    pr = np.c_[np.ones(len(te)), te[cols].values] @ b_
    out.append(1 - ((yt - pr) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
print(f"  mean R2 = {np.mean(out):+.4f}   per cutoff {[round(x, 3) for x in out]}")

# does the same pattern exist in the REAL test frame?
te = D.load_test()
g = te.groupby(ID, observed=True).agg(n=(DATE, "size"), d0=(DATE, "min"), d1=(DATE, "max"))
g["span"] = (g.d1 - g.d0).dt.days + 1
g["density"] = g.n / g.span
g["tail_gap"] = (pd.Timestamp("2026-07-31") - g.d1).dt.days
print(f"\n=== the REAL test frame, {len(g):,} meters ===")
print(f"  density  == 1.0 : {(g.density > 0.9999).mean():.2%}")
print(f"  density  <  0.99: {(g.density < 0.99).mean():.2%}")
print(f"  tail_gap == 0   : {(g.tail_gap == 0).mean():.2%}")
print(f"  tail_gap >  7   : {(g.tail_gap > 7).mean():.2%}")
