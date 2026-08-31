"""Q25: how much of a submission is the SEED?  (one seed per process)

`train.py: run_full` and the shipping notebook both fit ONCE. The fold harness
that produced every number on record averaged TWO seeds (train.py:278), and the
shipping params carry `feature_fraction = 0.7` + `bagging_fraction = 0.8`, so
the fit is genuinely seed-dependent. Every board submission was therefore a
single draw from a distribution the folds were averaging over.

WHAT DECIDES IT is measurable at the real cutoff with NO TARGETS: the per-row
across-seed sd of pred_log, sigma. Averaging k seeds removes sigma^2*(1-1/k)
from the warm mean squared error. Cold rows are routed deterministically to the
prior (COLD_PRIOR = 0.0) so they carry no seed variance -- q25_sigma.py checks
that empirically rather than assuming it.

CAVEATS, recorded before the run (NEXT-SESSION item 1):
  * This is a VARIANCE reduction, not a bias correction. Section 9b's retired
    hypothesis says nothing about it either way.
  * k seeds cost k x the fit time inside the Kaggle kernel. There is no shared
    work to amortise here -- check the kernel time limit before promising any k.
  * sigma from few seeds is a noisy estimate (chi-square, k-1 df): ~50%
    relative error at k=3, ~35% at k=5.

USAGE:  q25_seedvar.py <seed>     -- writes q25_results_pred_seed<seed>.npy
Then:   q25_sigma.py              -- pools whatever seed files exist.

MEMORY (this is why it is one seed per process): the box has 15GB with ~10GB
held by the user's browser and editor. The design matrix is 3.5M x 165 and the
build peaks at ~7.6GB. Two earlier attempts were OOM-killed -- the first by a
concurrent check_leakage.py, the second by a shrink() that copied the frame
before freeing the original. Building and fitting ONE seed per process keeps
the peak at the known-survivable level and returns all of it to the OS on exit.
Do not run anything else heavy alongside this.

Mirrors notebooks/_gen/build_kaggle.py: same PARAMS, ROUNDS, FEATURES,
PRIOR_* switches, cutoffs and min_hist. BOUNDARY stays False (= #8).
"""
import sys, time
sys.path.insert(0, "/home/sarpowsky/Development/Projects/GDZ-DATATHON/src")
import numpy as np, pandas as pd
import config as C, data as D, features as F, train as T
from samples import build_training_frame, rolling_cutoffs

SEED = int(sys.argv[1])
BASE = "/home/sarpowsky/Development/Projects/GDZ-DATATHON/models/_an/q25_results"

PARAMS = {**T.PARAMS, "learning_rate": 0.02, "num_leaves": 31,
          "min_data_in_leaf": 100, "feature_fraction": 0.7,
          "seed": SEED, "bagging_seed": SEED, "feature_fraction_seed": SEED,
          "data_random_seed": SEED, "extra_seed": SEED}
ROUNDS = 2000
FEATURES = "agrilite"
COLD_PRIOR, COLD_SEAS, BOUNDARY = 0.0, 1.0, False
F.PRIOR_ACTIVE_DAYS = 91
F.PRIOR_ACTIVE_ORDINAL_GUC = True
F.PRIOR_ACTIVE_EXTRA_LAYERS = [(("tanim_len",), 40.0)]

tr, te = D.load_train(), D.load_test()
cut = pd.Timestamp(C.TRAIN_END)
cuts = rolling_cutoffs(tr[C.DATE].min() + pd.Timedelta(days=120),
                       cut - pd.Timedelta(days=1), 30)
t0 = time.time()
Xtr = build_training_frame(tr, cuts, horizon=C.HORIZON_DAYS,
                           max_target_date=cut, min_hist_days=120, verbose=False)
Xte = F.build(tr, te, cut)
cols = [c for c in F.feature_columns(Xtr, FEATURES) if c in Xte.columns]
Xte = T.align_categories(Xtr, Xte, cols)
ytr = np.log1p(Xtr[C.TARGET])
print(f"seed {SEED} | frame {time.time()-t0:.0f}s | train {len(Xtr):,} | "
      f"test {len(Xte):,} | feats {len(cols)}", flush=True)

t1 = time.time()
model = T.fit(Xtr, ytr, cols=cols, rounds=ROUNDS, params=PARAMS)
pred_log = model.predict(Xte[cols])
pred_log = T.apply_cold_prior(pred_log, Xte, COLD_PRIOR, COLD_SEAS)
pred_log = T.apply_boundary(pred_log, Xte, tr, BOUNDARY)
pred = np.clip(np.expm1(pred_log), 0, None)
np.save(f"{BASE}_pred_seed{SEED}.npy", pred_log.astype(np.float64))
if not pd.io.common.file_exists(f"{BASE}_iscold.npy"):
    np.save(f"{BASE}_iscold.npy", (Xte["is_cold"].to_numpy() == 1))
print(f"seed {SEED}: fit {time.time()-t1:.0f}s | pred mean {pred.mean():.1f} "
      f"median {np.median(pred):.1f} | saved", flush=True)
