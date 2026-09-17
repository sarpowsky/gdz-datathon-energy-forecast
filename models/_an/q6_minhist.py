"""Q6: April is 16.5% of test ROWS, not 25%. Re-value --min-hist 89.

What does --min-hist 89 actually add? rolling_cutoffs starts at
train_start + min_hist, so 120 -> first cutoff 2025-05-01 and 89 -> 2025-03-31.
The question is which TARGET months that extra block supplies.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D
from config import DATE, ID, TARGET, TRAIN_END
from samples import rolling_cutoffs

tr, te = D.load_train(), D.load_test()
print("=== test frame: days vs rows by month ===")
tm = te.groupby(te[DATE].dt.to_period("M")).size()
days = te.groupby(te[DATE].dt.to_period("M"))[DATE].nunique()
t = pd.DataFrame({"days": days, "rows": tm})
t["day_share"] = t.days / t.days.sum()
t["row_share"] = t.rows / t.rows.sum()
print(t.assign(day_share=lambda d: (d.day_share*100).round(1),
               row_share=lambda d: (d.row_share*100).round(1)).to_string())

print("\n=== which target months each training config supplies (full fit) ===")
cut = pd.Timestamp(TRAIN_END)
for mh in (120, 89):
    cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=mh),
                           cut - pd.Timedelta(days=1), 30)
    cuts = [c for c in cuts if (c - tr[DATE].min()).days >= mh]
    rows_by_month = {}
    for c in cuts:
        end = min(c + pd.Timedelta(days=122), cut)
        tgt = tr[(tr[DATE] > c) & (tr[DATE] <= end)]
        for m, n in tgt.groupby(tgt[DATE].dt.month).size().items():
            rows_by_month[m] = rows_by_month.get(m, 0) + n
    s = pd.Series(rows_by_month).sort_index()
    print(f"\n  --min-hist {mh}: {len(cuts)} cutoffs, first {cuts[0].date()}, "
          f"{s.sum():,} training rows")
    aj = s.reindex([4,5,6,7]).fillna(0)
    print(f"    Apr-Jul target rows: {int(aj.sum()):,} ({aj.sum()/s.sum():.1%} of the frame)")
    print("    " + "  ".join(f"m{m}={int(v):,}" for m, v in s.items()))

print("\n=== what the extra 2025-03-31 cutoff contributes on its own ===")
c = pd.Timestamp("2025-03-31")
end = c + pd.Timedelta(days=122)
tgt = tr[(tr[DATE] > c) & (tr[DATE] <= end)]
print(f"  window {(c+pd.Timedelta(days=1)).date()} .. {end.date()}  rows {len(tgt):,}")
print("  by month: " + "  ".join(
    f"m{m}={n:,}" for m, n in tgt.groupby(tgt[DATE].dt.month).size().items()))
print(f"  meters {tgt[ID].nunique():,}")

print("\n\n=== the transfer test: does the FOLD's coverage jump match the REAL one? ===")
FOLDS = [("aug_sep_2025", "2025-07-31"), ("dec_mar_2026", "2025-11-30"),
         ("REAL", TRAIN_END)]
for name, cut in FOLDS:
    cut = pd.Timestamp(cut)
    out = {}
    for mh in (120, 89):
        cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=mh),
                               cut - pd.Timedelta(days=1), 30)
        cuts = [c for c in cuts if (c - tr[DATE].min()).days >= mh]
        tot = aj = 0
        for c in cuts:
            end = min(c + pd.Timedelta(days=122), cut)
            g = tr[(tr[DATE] > c) & (tr[DATE] <= end)]
            tot += len(g); aj += int(g[DATE].dt.month.isin([4,5,6,7]).sum())
        out[mh] = (tot, aj, aj/tot if tot else 0)
    a, b = out[120], out[89]
    print(f"  {name:13s} Apr-Jul target share {a[2]:.1%} -> {b[2]:.1%} "
          f"(+{b[2]-a[2]:.1%} pts);  rows {a[0]:,} -> {b[0]:,}")
