"""Fold construction.

The real task is: given everything up to 2026-03-31, predict 2026-04-01..07-31
(122 days, no intermediate actuals). A fold must reproduce all three of:
  (a) a 122-day blind horizon,
  (b) the Apr-Jul season,
  (c) >= 1 year of prior history (so per-meter month profiles exist).
No fold in this data satisfies all three -- see docs/MODELING-PLAN.md.
Use both folds below and treat their disagreement as the real error bar.
"""
import pandas as pd

from config import DATE, VALID_FOLDS


def make_folds(train, folds=None):
    folds = folds or VALID_FOLDS
    for name, cut, vs, ve in folds:
        cut, vs, ve = map(pd.Timestamp, (cut, vs, ve))
        hist = train[train[DATE] <= cut]
        valid = train[(train[DATE] >= vs) & (train[DATE] <= ve)]
        yield name, cut, hist, valid


# RETIRED 2026-08-28: holdout_cold_meters / train.py --simulate-cold.
#
# It hid a random 25% of validation meters from `hist` to push the fold's
# cold-row share up towards the test's 22%. Three things were wrong with it:
#
#   1. It never made those meters cold for the MODEL. The rolling training
#      blocks are built from the full train frame, so the model had already
#      fitted their rows with every `m_*` feature present.
#   2. Removing a quarter of the fleet from `hist` moves every `g_*` table and
#      the nested prior for ALL rows, warm ones included. The headline score it
#      produced was therefore not comparable to the same fold without it -- it
#      was a different fold, not an instrumented one.
#   3. Cold-row SHARE turned out to be the wrong thing to match on. The fold
#      whose share was closest to the test's (`sep_dec_2025`, 21.2% vs 22.2%)
#      predicted a -0.09 leaderboard gain from cold routing; the realised gain
#      was -0.0147. What governs that gain is how mature the model is and what
#      season the cold rows sit in, not how many of them there are.
#
# What replaced it is model-free and therefore readable well below the ~0.005
# fold noise floor: fit the prior on history only, score it on the meters that
# genuinely first appear in the next 122 days, at five cutoffs
# (2025-08-31 .. 2025-12-31). That is how NEST_LAYERS and
# features.PRIOR_ACTIVE_DAYS were both measured.
