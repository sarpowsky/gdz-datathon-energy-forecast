"""Central configuration. Import from here rather than hardcoding paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
SUBS = ROOT / "submissions"
FIGS = ROOT / "reports" / "figures"

TRAIN_CSV = RAW / "train.csv"
TEST_CSV = RAW / "test.csv"
SAMPLE_SUB = RAW / "sample_submission.csv"

TARGET = "tuketim"
ID = "tanim"
DATE = "tarih"

# --- Competition calendar -------------------------------------------------
TRAIN_START = "2025-01-01"
TRAIN_END = "2026-03-31"
TEST_START = "2026-04-01"
TEST_END = "2026-07-31"
HORIZON_DAYS = 122

# Validation folds mirror the real task: predict Apr->Jul from a cutoff.
# Fold "2025" is the only true same-season analog available.
VALID_FOLDS = [
    # (name, cutoff_inclusive, valid_start, valid_end)
    # PRIMARY. The latest 122-day blind window the data allows. Maximum history
    # and the meter population closest to test's. Wrong season (winter, not
    # summer) -- that mismatch is the main known validation risk.
    ("dec_mar_2026", "2025-11-30", "2025-12-01", "2026-03-31"),
    # SECONDARY. Shorter, earlier window used only as a stability check.
    ("sep_dec_2025", "2025-08-31", "2025-09-01", "2025-12-31"),
    # COOLING RESPONSE. The only fold in this dataset that satisfies BOTH
    # conditions the weather features need:
    #   (a) history contains a summer, so per-meter cooling betas are
    #       estimable -- at this cutoff m_cdd_beta covers 81% of meters with
    #       median +0.045 log-kWh per degree-day;
    #   (b) the validation window is hot, so those betas are actually used.
    # A cutoff of 2025-05-31 fails (a): history holds mean CDD 0.14 and the
    # fitted betas come out at median -0.014, i.e. noise with the wrong sign.
    # A Dec-Mar window fails (b): CDD is ~0 throughout.
    # Horizon is 61 days, not 122, so its absolute score is NOT comparable to
    # the other folds -- read it only as: do the cooling features work.
    ("aug_sep_2025", "2025-07-31", "2025-08-01", "2025-09-30"),
]
# NOTE: there is still no Apr-Jul fold, and there cannot be one: it needs a
# 2025-03-31 cutoff, which leaves <90 days of history -- too thin for the
# meter-level features. `aug_sep_2025` is the closest available analog to the
# summer half of the horizon. Mitigation: docs/MODELING-PLAN.md "Validation
# risk", plus src/season_check.py on the final submission.
#
# One consequence worth stating explicitly, because it cannot be validated
# away: the per-meter weather-response coefficients (m_cdd_beta) need a summer
# INSIDE the history window. At the real cutoff (2026-03-31) history spans 15
# months and contains summer 2025, so they are well estimated. No fold can
# reproduce both that and an Apr-Jul target window.

# CONFIRMED from docs/evaluation.md: the official metric is RMSLE, lower is
# better, and negative predictions are treated as 0. L2 on log1p(target) is
# therefore exactly the competition objective -- do not change these.
METRIC = "rmsle"
LOG_TARGET = True

SEED = 42
