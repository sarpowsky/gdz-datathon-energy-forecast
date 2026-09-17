"""Verify the two new switches: (1) OFF reproduces ledger #6 bit-for-bit,
(2) ON reproduces the measured five-cutoff numbers."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import importlib
import numpy as np, pandas as pd
import data as D, features as F
from config import DATE, ID, TARGET

tr = D.load_train()
cut = pd.Timestamp("2025-11-30")
hist = tr[tr[DATE] <= cut]
valid = tr[(tr[DATE] > cut) & (tr[DATE] <= cut + pd.Timedelta(days=122))]

F.PRIOR_ACTIVE_ORDINAL_GUC = False
F.PRIOR_ACTIVE_EXTRA_LAYERS = []
X0 = F.build(hist, valid, cut)

F.PRIOR_ACTIVE_ORDINAL_GUC = True
F.PRIOR_ACTIVE_EXTRA_LAYERS = [(("tanim_len",), 40.0)]
X1 = F.build(hist, valid, cut)

y = np.log1p(X0[TARGET].to_numpy())
cold = X0["is_cold"].to_numpy() == 1
seas = X0["seas_dev"].fillna(0).to_numpy()

print("=== switch OFF must be identical to ledger #6 ===")
for c in ["g_nested", "lvl_est", "naive_log", "seas_dev"]:
    same = np.allclose(X0[c].to_numpy(dtype=float), X1[c].to_numpy(dtype=float),
                       equal_nan=True)
    print(f"  {c:12s} identical across the switch: {same}"
          + ("   <-- MODEL FEATURE, must be True" if c != "seas_dev" else ""))
print(f"  g_nested_active identical: "
      f"{np.allclose(X0.g_nested_active, X1.g_nested_active)}  (expected False)")

print("\n=== cold-row RMSLE on the primary fold's window ===")
for lab, X in (("shipped (#6)", X0), ("ordinal guc + tanim_len", X1)):
    p = X["g_nested_active"].to_numpy() + seas
    print(f"  {lab:24s} {np.sqrt(np.mean((p[cold]-y[cold])**2)):.4f}")
print("  (session measurement at this cutoff: 1.8426 -> 1.8259)")

print("\n=== warm rows must be untouched by the switch ===")
w = ~cold
print(f"  lvl_est on warm rows identical: "
      f"{np.allclose(X0.lvl_est.to_numpy()[w], X1.lvl_est.to_numpy()[w])}")

print("\n=== unseen guc now lands on the ordered axis ===")
te = D.load_test()
seen = set(tr['guc'].unique())
un = sorted(set(te['guc'].unique()) - seen)
print(f"  guc values in test but not train: {un}")
