"""Post-mortem: dropping cold rows is not uniform across the rolling blocks.

Cold rows concentrate in the MIDDLE cutoffs. The late cutoffs have their target
windows truncated by max_target_date, so they are winter-target blocks. If the
drop reweights the frame toward those, it changes the season mix the model is
fitted on -- an unintended side effect nobody controlled for.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D
from config import DATE, TRAIN_END
from samples import build_training_frame, rolling_cutoffs

tr = D.load_train()
cut = pd.Timestamp(TRAIN_END)
cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=120),
                       cut - pd.Timedelta(days=1), 30)
X = build_training_frame(tr, cuts, horizon=122, max_target_date=cut,
                         min_hist_days=120, verbose=False)
X["month"] = X[DATE].dt.month
X["aj"] = X["month"].isin([4, 5, 6, 7])

print("=== per-cutoff block: how much does the drop remove? ===")
g = X.groupby("cutoff").agg(rows=("is_cold", "size"), cold=("is_cold", "sum"),
                            aj=("aj", "sum"))
g["cold_pct"] = g.cold / g.rows
g["kept"] = g.rows - g.cold
g["share_before"] = g.rows / g.rows.sum()
g["share_after"] = g.kept / g.kept.sum()
g["reweight"] = g.share_after / g.share_before
print(g[["rows", "cold", "cold_pct", "share_before", "share_after", "reweight"]]
      .round(4).to_string())

print("\n=== the season mix the model is fitted on ===")
for lab, d in (("keep cold", X), ("drop cold", X[X.is_cold == 0])):
    m = d.groupby("month").size()
    aj = int(d["aj"].sum())
    print(f"  {lab:10s} rows {len(d):>9,}  Apr-Jul target rows {aj:>9,} "
          f"({aj/len(d):.2%})")
print("\n  by target month (share of frame):")
a = X.groupby("month").size() / len(X)
b = X[X.is_cold == 0].groupby("month").size() / (X.is_cold == 0).sum()
t = pd.DataFrame({"keep": a, "drop": b})
t["change_pp"] = (t["drop"] - t["keep"]) * 100
print(t.round(4).to_string())

print("\n=== does the drop also change the meter-history mix? ===")
w = X[X.is_cold == 0]
print(f"  warm training rows are unchanged in count: {len(w):,}")
print("  (so any effect runs through the BLOCK reweighting above, not through"
      "\n   which warm rows are present)")
