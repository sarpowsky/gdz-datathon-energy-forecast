"""Q8b: the transfer variable for dropping cold training rows is the cold SHARE
of the training frame. Measure it at both folds and at the real cutoff, so the
gain can be interpolated rather than extrapolated (the §4a discipline)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D
from config import DATE, TRAIN_END
from samples import build_training_frame, rolling_cutoffs

tr = D.load_train()
for name, cut in [("aug_sep_2025", "2025-07-31"), ("dec_mar_2026", "2025-11-30"),
                  ("REAL full fit", TRAIN_END)]:
    cut = pd.Timestamp(cut)
    cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=120),
                           cut - pd.Timedelta(days=1), 30)
    X = build_training_frame(tr, cuts, horizon=122, max_target_date=cut,
                             min_hist_days=120, verbose=False)
    n, nc = len(X), int(X.is_cold.sum())
    print(f"{name:14s} train rows {n:>9,}  cold {nc:>8,}  share {nc/n:.1%}", flush=True)
