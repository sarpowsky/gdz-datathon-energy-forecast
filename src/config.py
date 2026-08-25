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
]
# NOTE: there is deliberately NO Apr-Jul validation fold. Validating on
# Apr-Jul 2025 would require a 2025-03-31 cutoff, leaving <90 days of history --
# too thin to build the meter-level features the model runs on. The consequence
# is that the summer ramp (Jul mean is 2.7x May) is never validated directly.
# Mitigation: see docs/MODELING-PLAN.md "Validation risk".

# CONFIRMED from docs/evaluation.md: the official metric is RMSLE, lower is
# better, and negative predictions are treated as 0. L2 on log1p(target) is
# therefore exactly the competition objective -- do not change these.
METRIC = "rmsle"
LOG_TARGET = True

SEED = 42
