"""Q8: cold rows are 11% of the training frame and every one of them is routed
to the prior at test time (--cold-prior 0.0). So what are they doing in
training? Measure dropping them; warm RMSLE is the readable number (sd 0.007).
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
FOLDS = [("dec_mar_2026", "2025-11-30", "2025-12-01", "2026-03-31"),
         ("aug_sep_2025", "2025-07-31", "2025-08-01", "2025-09-30")]

tr = D.load_train()
out = []
for name, cut, vs, ve in FOLDS:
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
    yva = np.log1p(Xva[TARGET])
    cold_va = Xva["is_cold"].to_numpy() == 1
    n_cold = int(Xtr.is_cold.sum())
    print(f"\n### {name}: train {len(Xtr):,} rows, {n_cold:,} cold "
          f"({n_cold/len(Xtr):.1%}); valid warm {int((~cold_va).sum()):,}", flush=True)
    for arm, sel in [("keep cold (shipped)", None),
                     ("drop cold from train", Xtr.is_cold == 0)]:
        Xa = Xtr if sel is None else Xtr[sel].reset_index(drop=True)
        for seed in (42, 1, 2):
            t0 = time.time()
            m = T.fit(Xa, np.log1p(Xa[TARGET]), Xva2, yva, cols, rounds=ROUNDS,
                      params={**PARAMS, "seed": seed, "verbosity": -1})
            p = T.apply_cold_prior(
                m.predict(Xva2[cols], num_iteration=m.best_iteration), Xva, 0.0, 1.0)
            pr, y = T.to_raw(p), Xva[TARGET].values
            rec = dict(fold=name, arm=arm, seed=seed, rows=len(Xa),
                       best_iter=m.best_iteration, overall=M.rmsle(y, pr),
                       warm=M.rmsle(y[~cold_va], pr[~cold_va]),
                       cold=M.rmsle(y[cold_va], pr[cold_va]), secs=round(time.time()-t0))
            out.append(rec)
            print(f"  {arm:22s} seed={seed}  warm={rec['warm']:.4f} "
                  f"overall={rec['overall']:.4f} iter={rec['best_iter']} "
                  f"({rec['secs']}s)", flush=True)
            pd.DataFrame(out).to_csv(
                "/home/sarpowsky/Development/Projects/GDZ-DATATHON/models/_an/q8_results.csv",
                index=False)
df = pd.DataFrame(out)
print("\n=== summary (warm RMSLE is the readable number, sd ~0.007) ===")
print(df.groupby(["fold", "arm"]).agg(
    warm_mean=("warm", "mean"), warm_sd=("warm", "std"),
    overall_mean=("overall", "mean"), iter_mean=("best_iter", "mean")).round(4).to_string())
