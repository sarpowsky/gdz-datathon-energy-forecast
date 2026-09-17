"""Post-mortem 2: do cold training rows anchor the NaN branch that THIN-history
warm meters also traverse? If so the regression should live in low-n_obs warm
meters, and the real cutoff should have proportionally more of them than the
folds where dropping won."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D
from config import DATE, ID, TRAIN_END

tr, te = D.load_train(), D.load_test()
BINS = [0, 10, 30, 60, 120, 240, 10**6]
LBL = ["1-10", "11-30", "31-60", "61-120", "121-240", "240+"]

def profile(cut, future, label):
    cut = pd.Timestamp(cut)
    hist = tr[tr[DATE] <= cut]
    n = hist.groupby(ID, observed=True).size()
    warm = future[future[ID].isin(set(n.index))].copy()
    warm["n_obs"] = warm[ID].map(n)
    warm["bin"] = pd.cut(warm.n_obs, BINS, labels=LBL)
    s = warm.groupby("bin", observed=True).size()
    return label, s / s.sum(), len(warm)

rows = {}
for name, cut, vs, ve in [
        ("aug_sep_2025 (drop HURT)", "2025-07-31", "2025-08-01", "2025-09-30"),
        ("sep_dec_2025 (drop ~0)",   "2025-08-31", "2025-09-01", "2025-12-31"),
        ("dec_mar_2026 (drop WON)",  "2025-11-30", "2025-12-01", "2026-03-31")]:
    fut = tr[(tr[DATE] >= vs) & (tr[DATE] <= ve)]
    lab, s, n = profile(cut, fut, name)
    rows[lab] = s
lab, s, n = profile(TRAIN_END, te, "REAL test (drop LOST +0.0086)")
rows[lab] = s

t = pd.DataFrame(rows).T
print("=== share of WARM rows by the meter's history length at the cutoff ===")
print((t * 100).round(1).to_string())
print("\n=== thin-history warm share (<=60 observations) ===")
for k in t.index:
    thin = t.loc[k, ["1-10", "11-30", "31-60"]].sum()
    print(f"  {k:32s} {thin*100:5.1f}%")
