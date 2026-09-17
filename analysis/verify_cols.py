"""Is any column the MODEL sees changed by the two new prior switches?
Checked at the real cutoff on the full test matrix, not on a fold."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D, features as F
from config import TRAIN_END

tr, te = D.load_train(), D.load_test()
cut = pd.Timestamp(TRAIN_END)

F.PRIOR_ACTIVE_ORDINAL_GUC = False; F.PRIOR_ACTIVE_EXTRA_LAYERS = []
A = F.build(tr, te, cut)
F.PRIOR_ACTIVE_ORDINAL_GUC = True;  F.PRIOR_ACTIVE_EXTRA_LAYERS = [(("tanim_len",), 40.0)]
B = F.build(tr, te, cut)

cols = F.feature_columns(A, "agrilite")
print(f"model columns: {len(cols)}   'g_nested_active' among them: "
      f"{'g_nested_active' in cols}")
diff = []
for c in cols:
    a, b = A[c], B[c]
    if str(a.dtype) == "category":
        same = a.astype(str).equals(b.astype(str))
    else:
        same = np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float),
                           equal_nan=True, rtol=0, atol=0)
    if not same:
        diff.append(c)
print(f"model columns that CHANGE across the switch: {diff if diff else 'NONE'}")
d = B["g_nested_active"].to_numpy() - A["g_nested_active"].to_numpy()
print(f"\ng_nested_active (post-processing only): mean shift {d.mean():+.4f}, "
      f"sd {d.std():.4f}, changed on {int((np.abs(d)>1e-12).sum()):,} rows")
