"""Q13: early-stop the folds on WARM rows only, and re-check what that changes.

The fold harness used to early-stop on the whole validation set. With
--cold-prior 0.0 every cold row's model prediction is discarded, so the
stopping rule was driven by a population the model is never used for.

Arms, all on IDENTICAL frames per fold (built once):
  es=all    the old behaviour
  es=warm   the fix
  es=none   fixed 2000 rounds -- what run_full actually does

crossed with --base-margin {none, lvl_est}, because the recorded objection to
lvl_est was best_iteration instability (48 / 315 / 12), which is an objection
to early stopping and therefore may be an artefact of the same bug.
"""
import sys, time, json
sys.path.insert(0, "/home/sarpowsky/Development/Projects/GDZ-DATATHON/src")
import numpy as np, pandas as pd
import data as D, features as F, metrics as M, train as T
from config import DATE, TARGET
from samples import build_training_frame, rolling_cutoffs

PARAMS = {"learning_rate": 0.02, "num_leaves": 31,
          "min_data_in_leaf": 100, "feature_fraction": 0.7}
ROUNDS = 2000
SEEDS = (42,)
OUT = "/home/sarpowsky/Development/Projects/GDZ-DATATHON/models/_an/q13_results.csv"

FOLDS = [("dec_mar_2026", "2025-11-30", "2025-12-01", "2026-03-31"),
         ("sep_dec_2025", "2025-08-31", "2025-09-01", "2025-12-31"),
         ("aug_sep_2025", "2025-07-31", "2025-08-01", "2025-09-30")]

out = []
for name, cut, vs, ve in FOLDS:
    cut = pd.Timestamp(cut)
    hist = tr_hist = None
    tr = D.load_train()
    hist = tr[tr[DATE] <= cut]
    valid = tr[(tr[DATE] >= vs) & (tr[DATE] <= ve)]
    cuts = rolling_cutoffs(tr[DATE].min() + pd.Timedelta(days=120),
                           cut - pd.Timedelta(days=1), 30)
    Xtr = build_training_frame(tr, cuts, horizon=122, max_target_date=cut,
                               min_hist_days=120, verbose=False)
    Xva = F.build(hist, valid, cut)
    cols = [c for c in F.feature_columns(Xtr, "agrilite") if c in Xva.columns]
    Xva2 = T.align_categories(Xtr, Xva, cols)
    cold = Xva["is_cold"].to_numpy() == 1
    y = Xva[TARGET].values
    yva = np.log1p(Xva[TARGET])
    ytr = np.log1p(Xtr[TARGET])

    naive = T.to_raw(Xva["naive_log"].to_numpy())
    print(f"\n### {name}  train {len(Xtr):,} ({Xtr.is_cold.mean():.1%} cold) | "
          f"valid {len(Xva):,} ({cold.mean():.1%} cold) | {len(cols)} feats",
          flush=True)
    print(f"  naive        overall={M.rmsle(y, naive):.4f}  "
          f"warm={M.rmsle(y[~cold], naive[~cold]):.4f}  "
          f"cold={M.rmsle(y[cold], naive[cold]):.4f}", flush=True)

    for margin in ("none", "lvl_est"):
        init_tr = T.base_margin(Xtr, margin)
        init_va = T.base_margin(Xva2, margin)
        for es in ("all", "warm", "none"):
            for seed in SEEDS:
                t0 = time.time()
                es_mask = T.early_stop_mask(Xva2, es, 0.0)
                m = T.fit(Xtr, ytr,
                          None if es == "none" else Xva2,
                          None if es == "none" else yva,
                          cols, rounds=ROUNDS,
                          params={**PARAMS, "seed": seed, "verbosity": -1},
                          init_tr=init_tr,
                          init_va=None if es == "none" else init_va,
                          es_mask=es_mask)
                nit = m.best_iteration if (m.best_iteration or 0) > 0 else None
                pl = m.predict(Xva2[cols], num_iteration=nit)
                if init_va is not None:
                    pl = pl + init_va
                pl = T.apply_cold_prior(pl, Xva, 0.0, 1.0)
                pr = T.to_raw(pl)
                rec = dict(fold=name, margin=margin, es=es, seed=seed,
                           best_iter=int(m.best_iteration or 0),
                           overall=M.rmsle(y, pr),
                           warm=M.rmsle(y[~cold], pr[~cold]),
                           cold=M.rmsle(y[cold], pr[cold]),
                           naive_overall=M.rmsle(y, naive),
                           naive_warm=M.rmsle(y[~cold], naive[~cold]),
                           secs=round(time.time() - t0))
                out.append(rec)
                pd.DataFrame(out).to_csv(OUT, index=False)
                print(f"  margin={margin:8s} es={es:5s} seed={seed}  "
                      f"iter={rec['best_iter']:5d}  overall={rec['overall']:.4f}  "
                      f"warm={rec['warm']:.4f}  cold={rec['cold']:.4f}  "
                      f"({rec['secs']}s)", flush=True)
    del Xtr, Xva, Xva2, tr, hist, valid

df = pd.DataFrame(out)
print("\n=== warm RMSLE by fold x arm ===")
print(df.pivot_table(index=["fold"], columns=["margin", "es"], values="warm").round(4).to_string())
print("\n=== overall RMSLE by fold x arm ===")
print(df.pivot_table(index=["fold"], columns=["margin", "es"], values="overall").round(4).to_string())
print("\n=== best_iter ===")
print(df.pivot_table(index=["fold"], columns=["margin", "es"], values="best_iter").round(0).to_string())
