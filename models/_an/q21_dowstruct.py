"""Q21: is the within-meter-month daily residual NOISE, or is it STRUCTURE?

The cold prior (train.cold_prior_log) is `lvl + lam*seas_dev`, and seas_dev is a
district x MONTH index. So for the 22.16% of test rows routed to it, the
prediction is a step function constant inside each calendar month. All
within-month daily variation is unmodelled.

q15/S3f measured that residual at 0.2819 RMSLE and named it "within-meter-month
daily noise" -- irreducible. That was never tested. If part of it is day-of-week
/ holiday / within-month structure, it is shared across meters, estimable from
history alone, and therefore reachable for COLD meters too.

Model-free. Fit a deviation index on history <= cutoff, apply to the horizon,
score out-of-sample. No model is trained.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D, calendar_tr as CAL
from config import DATE, TARGET, ID

tr = D.load_train()
tr["l"] = np.log1p(tr[TARGET].clip(lower=0))
cal = CAL.load()
cols = [c for c in cal.columns if c.startswith("c_")]
tr = tr.merge(cal[[DATE] + cols], on=DATE, how="left")
tr["ym"] = tr[DATE].dt.to_period("M")
tr["dow"] = tr[DATE].dt.dayofweek
tr["mon"] = tr[DATE].dt.month
tr["dom"] = tr[DATE].dt.day

# within-meter-month deviation: mean 0 inside every (meter, month) by construction
tr["dev"] = tr["l"] - tr.groupby([ID, "ym"], observed=True)["l"].transform("mean")
n_mm = tr.groupby([ID, "ym"], observed=True)[DATE].transform("size")
tr = tr[n_mm >= 20]          # need a real month to define a deviation
print(f"{len(tr):,} rows, {tr[ID].nunique():,} meters, "
      f"total within-meter-month sd = {tr['dev'].std():.4f}")

hol = "c_is_holiday" if "c_is_holiday" in tr.columns else None
ari = "c_is_arife"   if "c_is_arife"   in tr.columns else None
print("calendar cols:", cols[:12])

def r2(dev, pred):
    dev = np.asarray(dev, float); pred = np.asarray(pred, float)
    return 1.0 - np.sum((dev - pred) ** 2) / np.sum(dev ** 2)

def fit_apply(hist, val, keys):
    idx = hist.groupby(keys, observed=True)["dev"].mean().rename("p")
    return val.join(idx, on=keys)["p"].fillna(0.0).to_numpy()

CUTS = ["2025-07-31", "2025-08-31", "2025-09-30", "2025-10-31", "2025-11-30"]
SPECS = {
    "month x dow":            ["mon", "dow"],
    "dow only":               ["dow"],
    "month x dow + holiday":  ["mon", "dow", hol] if hol else None,
    "ilce x month x dow":     ["ilce", "mon", "dow"],
    "month x day-of-month":   ["mon", "dom"],
}
rows = []
for cs in CUTS:
    cut = pd.Timestamp(cs); end = cut + pd.Timedelta(days=122)
    hist = tr[tr[DATE] <= cut]
    val = tr[(tr[DATE] > cut) & (tr[DATE] <= end)]
    if not len(val):
        continue
    rec = {"cutoff": cs, "val_rows": len(val), "dev_sd": val["dev"].std()}
    for name, keys in SPECS.items():
        if keys is None:
            continue
        rec[name] = r2(val["dev"], fit_apply(hist, val, keys))
    rows.append(rec)

R = pd.DataFrame(rows)
print("\n=== out-of-sample R2 on the within-meter-month deviation ===")
print(R.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nmean:", {c: round(R[c].mean(), 4) for c in R.columns if c not in ("cutoff", "val_rows")})

# The season that actually matters: fit WITHOUT Apr-Jul 2025, score ON Apr-Jul 2025.
m = tr[DATE].between("2025-04-01", "2025-07-31")
hist, val = tr[~m], tr[m]
print(f"\n=== clause (c) check: target = Apr-Jul 2025 ({len(val):,} rows) ===")
for name, keys in SPECS.items():
    if keys is None:
        continue
    print(f"  {name:24s} R2 = {r2(val['dev'], fit_apply(hist, val, keys)):+.4f}")

if hol:
    print("\n=== holiday / eve effect on the deviation (all rows) ===")
    for c in [hol, ari] + [x for x in ("c_is_admin_leave",) if x in tr.columns]:
        if c and c in tr.columns:
            g = tr.groupby(c, observed=True)["dev"].agg(["mean", "size"])
            print(f"  {c}: {g['mean'].to_dict()}  n={g['size'].to_dict()}")
    print("\n  by weekday (mean dev):")
    print("   ", tr.groupby("dow")["dev"].mean().round(4).to_dict())
R.to_csv(ROOT / "models/_an/q21_results.csv", index=False)
