"""The final recipe: the configuration behind the private-leaderboard result.

Private RMSLE 1.03576, 91st of 493, from Kaggle upload #11 (docs/LEDGER.md).
This module is its single source of truth. Two things read it:

  notebooks/_gen/build_kaggle.py   the Kaggle scoring notebook that produced it
  src/reproduce.py                 the same run from the command line

Change a value here, then regenerate the notebook; nothing detects a stale one.

`src/train.py` is the experiment harness and keeps its own defaults, which are
NOT this recipe. The notes below say what each value is and where it was
measured; the full reasoning is in the Kaggle notebook's narrative (3b-3f) and
in the ledger.
"""

# LightGBM overrides on top of train.PARAMS (objective, bagging, L2, ...).
# From src/capacity_sweep.py: at 255 leaves the model memorised the external
# columns and the winter fold got worse.
PARAMS = {"learning_rate": 0.02, "num_leaves": 31,
          "min_data_in_leaf": 100, "feature_fraction": 0.7}

# Fixed boosting rounds: the full fit has no validation set to stop on.
# #10 (2000) and #11 (3000) scored 1.03992 and 1.03996 on the public board,
# 0.016 sigma apart. 3000 because #11 is the upload that produced the private
# score, not because it is known to be better: #10's private score was never
# recorded.
ROUNDS = 3000

# Seeds averaged in log space (ledger section k). Warm rows carry a per-row
# seed sd of 0.0701; averaging k fits removes sigma^2 * (1 - 1/k) of warm
# squared error. Cold rows are routed to the prior and carry none.
SEEDS = (42, 7, 1337, 2024, 99)

# Feature set: everything except the bulk atmospheric-demand columns of the
# agronomic block (features.feature_columns). docs/EXTERNAL-DATA.md section 6.
FEATURES = "agrilite"

# Rolling-origin training frame (src/samples.py): one block every CUTOFF_STEP
# days, starting once MIN_HIST_DAYS of history exist.
CUTOFF_STEP = 30
MIN_HIST_DAYS = 120

# --- post-processing (train.py) ------------------------------------------
# Weight kept on the MODEL for rows with no history. 0 routes every cold row to
# the nested prior: the model is worse on them than its own input `lvl_est`.
COLD_PRIOR = 0.0
# Weight of the district-month seasonal shape inside that prior. Keep it at 1:
# the folds' preference for 0 is an artefact (train.cold_prior_log).
COLD_SEAS = 1.0
# Log-space blend with the naive baseline; 1.0 is off. 0.7 cost 0.023 (#2).
BLEND_ALPHA = 1.0
# Partial-read shift at the edges of each meter's run. True reproduces #9,
# which moved the board by +0.00002.
BOUNDARY = False
# Drop cold rows from the TRAINING frame. True reproduces #7 (+0.0086, worse).
DROP_COLD_TRAIN = False

# --- the cold prior (features.py) -----------------------------------------
# Fitted only on meters still reporting at the cutoff (#6), with ordinal `guc`
# and a `tanim_len` layer on top (#8). These change `g_nested_active` alone,
# which the model never sees, so warm rows are unaffected.
PRIOR_ACTIVE_DAYS = 91
PRIOR_ACTIVE_ORDINAL_GUC = True
PRIOR_ACTIVE_EXTRA_LAYERS = [(("tanim_len",), 40.0)]


def configure(features):
    """Set the recipe's switches on the `features` module. Call it before
    building any frame; features.build() reads them at call time."""
    features.PRIOR_ACTIVE_DAYS = PRIOR_ACTIVE_DAYS
    features.PRIOR_ACTIVE_ORDINAL_GUC = PRIOR_ACTIVE_ORDINAL_GUC
    features.PRIOR_ACTIVE_EXTRA_LAYERS = list(PRIOR_ACTIVE_EXTRA_LAYERS)


def lgb_params(base, seed):
    """`base` (train.PARAMS) plus the recipe overrides and one fit's seeds.

    Only TRAINING-time seeds vary. `seed` and `data_random_seed` stay at the
    base value because they govern binning, and the binned Dataset is built
    once and shared by every fit; LightGBM refuses to change them on an
    existing Dataset.
    """
    return {**base, **PARAMS, "bagging_seed": seed,
            "feature_fraction_seed": seed, "extra_seed": seed}
