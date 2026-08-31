"""Q8c: the two folds disagree in sign, so (a) add a third cold-share point and
(b) run the confound control -- drop the SAME NUMBER of random WARM rows. If a
random drop helps too, the effect is about training-frame size, not coldness."""
import sys, time
sys.path.insert(0, "/home/sarpowsky/Development/Projects/GDZ-DATATHON/src")
import numpy as np, pandas as pd
import data as D, features as F, metrics as M, train as T
from config import DATE, TARGET
from samples import build_training_frame, rolling_cutoffs

PARAMS = {"learning_rate": 0.02, "num_leaves": 31,
          "min_data_in_leaf": 100, "feature_fraction": 0.7}
tr = D.load_train()
out = []


def go(name, cut, vs, ve, arms):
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
    yva = np.log1p(Xva[TARGET]); cold_va = Xva["is_cold"].to_numpy() == 1
    nc = int(Xtr.is_cold.sum())
    print(f"\n### {name}: {len(Xtr):,} rows, {nc:,} cold ({nc/len(Xtr):.1%})", flush=True)
    for arm in arms:
        for seed in (42, 1, 2):
            rng = np.random.default_rng(seed)
            if arm == "keep cold":
                Xa = Xtr
            elif arm == "drop cold":
                Xa = Xtr[Xtr.is_cold == 0].reset_index(drop=True)
            else:  # drop the same COUNT of random warm rows
                widx = np.where(Xtr.is_cold.to_numpy() == 0)[0]
                drop = rng.choice(widx, size=min(nc, len(widx)), replace=False)
                keep = np.setdiff1d(np.arange(len(Xtr)), drop)
                Xa = Xtr.iloc[keep].reset_index(drop=True)
            t0 = time.time()
            m = T.fit(Xa, np.log1p(Xa[TARGET]), Xva2, yva, cols, rounds=2000,
                      params={**PARAMS, "seed": seed, "verbosity": -1})
            p = T.apply_cold_prior(
                m.predict(Xva2[cols], num_iteration=m.best_iteration), Xva, 0.0, 1.0)
            pr, y = T.to_raw(p), Xva[TARGET].values
            rec = dict(fold=name, arm=arm, seed=seed, rows=len(Xa),
                       cold_share=nc/len(Xtr), best_iter=m.best_iteration,
                       overall=M.rmsle(y, pr), warm=M.rmsle(y[~cold_va], pr[~cold_va]))
            out.append(rec)
            print(f"  {arm:16s} seed={seed} warm={rec['warm']:.4f} "
                  f"overall={rec['overall']:.4f} iter={rec['best_iter']} "
                  f"({round(time.time()-t0)}s)", flush=True)
            pd.DataFrame(out).to_csv(
                "/home/sarpowsky/Development/Projects/GDZ-DATATHON/models/_an/q8c_results.csv",
                index=False)


# third cold-share point
go("sep_dec_2025", "2025-08-31", "2025-09-01", "2025-12-31", ["keep cold", "drop cold"])
# the size-vs-coldness control, on the fold where dropping won
go("dec_mar_2026", "2025-11-30", "2025-12-01", "2026-03-31", ["drop random warm"])

df = pd.DataFrame(out)
print("\n=== summary ===")
print(df.groupby(["fold", "arm"]).agg(
    cold_share=("cold_share", "first"), warm=("warm", "mean"), sd=("warm", "std"),
    iters=("best_iter", "mean")).round(4).to_string())
