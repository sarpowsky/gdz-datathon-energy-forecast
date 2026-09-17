"""Q14: is there a COMMISSIONING RAMP-UP -- a shape in days-since-start that
the flat cold prior does not carry?

§6b established that no available COLUMN moves cold R2 past ~0.17, i.e. the
LEVEL is a dead end. This asks a different question: not "what level", but
"does a brand-new meter sit BELOW its own settled level for its first weeks".
That is a shape, not a level, and it would apply to essentially the whole cold
population -- the 2026-05-11 batch commissions 41 days into the horizon.

It is a pure function of (meter, date) given the row set, which test.csv hands
us, so it is an INPUT, not a label (same argument as --boundary, EDA 9.3).

Confound to kill: a meter commissioned in April has its early days in spring
and its later days in summer, so the seasonal ramp alone would fake this.
Control = the SAME DISTRICT's established meters on the SAME DATE.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D
from config import DATE, TARGET

tr, te = D.load_train(), D.load_test()
tr = tr.assign(l=np.log1p(tr[TARGET].clip(lower=0)))

first = tr.groupby("tanim", observed=True)[DATE].min()
last = tr.groupby("tanim", observed=True)[DATE].max()
n_obs = tr.groupby("tanim", observed=True).size()
START = pd.Timestamp("2025-01-01")

# --- control: district-day mean among ESTABLISHED meters --------------------
est = tr[tr.tanim.map(first).eq(START)]
ctrl = est.groupby(["ilce", DATE], observed=True)["l"].mean().rename("ctrl")
print(f"control fleet: {est.tanim.nunique():,} meters present from {START.date()}, "
      f"{len(ctrl):,} (ilce,date) cells")

# --- new meters: commissioned inside the file, with settled history ---------
new = first[(first >= pd.Timestamp("2025-02-15"))].index
d = tr[tr.tanim.isin(new)].merge(ctrl, on=["ilce", DATE], how="inner").copy()
d["t0"] = d.tanim.map(first)
d["dsc"] = (d[DATE] - d["t0"]).dt.days
d["dev"] = d["l"] - d["ctrl"]

# settled level per meter: its own dev over days 61..150, needs >= 30 such days
settled = d[d.dsc.between(61, 150)].groupby("tanim", observed=True)["dev"].agg(["mean", "size"])
settled = settled[settled["size"] >= 30]["mean"].rename("settled")
d = d[d.tanim.isin(settled.index)].merge(settled, on="tanim")
d["r"] = d["dev"] - d["settled"]
print(f"ramp cohort: {d.tanim.nunique():,} meters commissioned >= 2025-02-15 "
      f"with >=30 settled days, {len(d):,} rows")

# --- the shape --------------------------------------------------------------
g = d[d.dsc <= 120].groupby("dsc")["r"].agg(["mean", "median", "size", "std"])
g["se"] = g["std"] / np.sqrt(g["size"])
print("\n=== deviation from own settled level, by days since commissioning ===")
print("(negative = the meter is running BELOW its eventual level)")
print("  dsc     mean   median      n      se")
for dsc in [0, 1, 2, 3, 4, 5, 6, 7, 10, 14, 21, 28, 35, 45, 60, 75, 90, 105, 120]:
    if dsc in g.index:
        r = g.loc[dsc]
        print(f"  {dsc:4d}  {r['mean']:+7.3f}  {r['median']:+7.3f}  {int(r['size']):5d}  {r['se']:.3f}")

print("\n=== banded (d=0 excluded: that is the --boundary partial read) ===")
bands = [(1, 3), (4, 7), (8, 14), (15, 21), (22, 30), (31, 45), (46, 60),
         (61, 90), (91, 120)]
for lo, hi in bands:
    s = d[d.dsc.between(lo, hi)]["r"]
    print(f"  d {lo:3d}-{hi:3d}  mean {s.mean():+.4f}  median {s.median():+.4f}  "
          f"n {len(s):6,d}  se {s.std()/np.sqrt(len(s)):.4f}")

# --- does it differ for BATCH-commissioned meters? -------------------------
bs = first[first >= pd.Timestamp("2025-02-15")].value_counts()
d["batch"] = d["t0"].map(bs)
print("\n=== by commissioning batch size ===")
for lab, m in [("solo/small (<10)", d.batch < 10), ("10-49", d.batch.between(10, 49)),
               ("big batch (>=50)", d.batch >= 50)]:
    s = d[m & d.dsc.between(1, 30)]["r"]
    s2 = d[m & d.dsc.between(31, 60)]["r"]
    print(f"  {lab:18s} d1-30 {s.mean():+.4f} (n {len(s):6,d})   "
          f"d31-60 {s2.mean():+.4f} (n {len(s2):6,d})")

# --- how much of the TEST frame would this touch? --------------------------
te_first = te.groupby("tanim", observed=True)[DATE].min()
warm_meters = set(tr.tanim.unique())
te2 = te.assign(t0=te.tanim.map(te_first))
te2["cold"] = ~te2.tanim.isin(warm_meters)
te2["dsc"] = (te2[DATE] - te2["t0"]).dt.days
c = te2[te2.cold]
print(f"\n=== test frame: {len(te2):,} rows, {int(c.shape[0]):,} cold "
      f"({c.shape[0]/len(te2):.1%}), {c.tanim.nunique():,} cold meters ===")
print("cold rows by days since that meter's FIRST TEST ROW:")
for lo, hi in [(0, 0), (1, 7), (8, 14), (15, 30), (31, 60), (61, 121)]:
    n = int(c.dsc.between(lo, hi).sum())
    print(f"  d {lo:3d}-{hi:3d}  {n:7,d} rows  ({n/len(c):5.1%} of cold, "
          f"{n/len(te2):5.1%} of test)")
print("\ncold-meter first-test-row dates, top 6:")
print(te_first[te_first.index.isin(c.tanim.unique())].value_counts().head(6).to_string())
