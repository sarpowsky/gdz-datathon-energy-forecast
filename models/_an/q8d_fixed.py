"""Q8d: the shipping configuration -- FIXED 2000 rounds, no early stopping.

The earlier arms early-stopped on a validation set that INCLUDES cold rows
whose predictions are then discarded by --cold-prior 0.0, so the stopping rule
was driven by a population we do not use the model for. The full fit has no
early stopping at all (ROUNDS=2000 fixed), so this is the comparison that
decides whether the change is shippable.
"""
import sys, time
sys.path.insert(0, "/home/sarpowsky/Development/Projects/GDZ-DATATHON/src")
import numpy as np, pandas as pd
import data as D, features as F, metrics as M, train as T
from config import DATE, TARGET
from samples import build_training_frame, rolling_cutoffs

PARAMS = {"learning_rate": 0.02, "num_leaves": 31,
          "min_data_in_leaf": 100, "feature_fraction": 0.7}
ROUNDS = 2000
tr = D.load_train()
out = []
for name, cut, vs, ve in [("dec_mar_2026", "2025-11-30", "2025-12-01", "2026-03-31"),
                          ("sep_dec_2025", "2025-08-31", "2025-09-01", "2025-12-31"),
                          ("aug_sep_2025", "2025-07-31", "2025-08-01", "2025-09-30")]:
    cut = pd.Timestamp(cut)
    hist = tr[tr[DATE] <= cut]
    valid = tr[(tr[DATE] >= vs) & (tr[DATE] <= ve)]
    cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=120),
                           cut - pd.Timedelta(days=1), 30)
    Xtr = build_training_frame(tr, cuts, horizon=122, max_target_date=cut,
                               min_hist_days=120, verbose=False)
    Xva = F.build(hist, valid, cut)
    cols = [c for c in F.feature_columns(Xtr, "agrilite") if c in Xva.columns]
    Xva2 = T.align_categories(Xtr, Xva, cols)
    cold_va = Xva["is_cold"].to_numpy() == 1
    nc = int(Xtr.is_cold.sum())
    print(f"\n### {name}: {len(Xtr):,} rows, {nc:,} cold ({nc/len(Xtr):.1%}) "
          f"| FIXED {ROUNDS} rounds, no early stopping", flush=True)
    for arm in ["keep cold", "drop cold"]:
        Xa = Xtr if arm == "keep cold" else Xtr[Xtr.is_cold == 0].reset_index(drop=True)
        for seed in (42, 1):
            t0 = time.time()
            m = T.fit(Xa, np.log1p(Xa[TARGET]), cols=cols, rounds=ROUNDS,
                      params={**PARAMS, "seed": seed, "verbosity": -1})
            p = T.apply_cold_prior(m.predict(Xva2[cols]), Xva, 0.0, 1.0)
            pr, y = T.to_raw(p), Xva[TARGET].values
            rec = dict(fold=name, arm=arm, seed=seed, rows=len(Xa),
                       cold_share=nc/len(Xtr), overall=M.rmsle(y, pr),
                       warm=M.rmsle(y[~cold_va], pr[~cold_va]))
            out.append(rec)
            print(f"  {arm:11s} seed={seed}  warm={rec['warm']:.4f}  "
                  f"overall={rec['overall']:.4f}  ({round(time.time()-t0)}s)", flush=True)
            pd.DataFrame(out).to_csv(
                "/home/sarpowsky/Development/Projects/GDZ-DATATHON/models/_an/q8d_results.csv",
                index=False)
df = pd.DataFrame(out)
print("\n=== FIXED-ROUNDS summary (this is the shipping configuration) ===")
s = df.groupby(["fold", "arm"]).agg(cold_share=("cold_share", "first"),
                                    warm=("warm", "mean"), overall=("overall", "mean"))
print(s.round(4).to_string())
print("\n=== warm delta (drop - keep); negative = dropping helps ===")
for f in df.fold.unique():
    d = s.loc[f]
    print(f"  {f:14s} cold_share {d.loc['keep cold','cold_share']:.1%}  "
          f"warm {d.loc['keep cold','warm']:.4f} -> {d.loc['drop cold','warm']:.4f}  "
          f"delta {d.loc['drop cold','warm']-d.loc['keep cold','warm']:+.4f}")
