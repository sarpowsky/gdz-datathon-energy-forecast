"""Central configuration. Import from here rather than hardcoding paths."""
import os
from pathlib import Path

def _repo_root(start):
    """Walk up from this file looking for the repo (the dir holding data/raw).

    Not just parents[1]: the Kaggle notebooks write these modules out to a
    scratch directory at an arbitrary depth, and a hardcoded parent count puts
    RAW somewhere that does not exist. Falls back to parents[1] off-repo, where
    the Kaggle branch below takes over anyway.
    """
    for d in (start, *start.parents):
        if (d / "data" / "raw" / "train.csv").is_file():
            return d
    return start.parents[0] if start.parents else start


ROOT = _repo_root(Path(__file__).resolve().parent)

# --- Kaggle -----------------------------------------------------------------
# On Kaggle, ROOT is wherever the repo got attached (a read-only Dataset), which
# is NOT where the competition CSVs live and NOT anywhere we may write. Both
# have to be resolved at import time or every path below is wrong.
# GDZ_KAGGLE_ROOT exists so the Kaggle branch is testable off Kaggle: point it
# at a fake tree and everything below resolves there. Default is the real thing,
# so behaviour on Kaggle is unchanged.
KAGGLE_ROOT = Path(os.environ.get("GDZ_KAGGLE_ROOT", "/kaggle"))
ON_KAGGLE = (KAGGLE_ROOT / "input").is_dir()


# How deep under /kaggle/input to look. Kaggle nests by owner, so a Dataset can
# land at input/datasets/<owner>/<slug>/<file> -- four levels, not the two the
# flat input/<slug>/<file> layout suggests. Searching only two silently misses a
# correctly attached Dataset, which reads exactly like "you forgot to attach it".
# 5 leaves room for a Dataset that keeps its files in a subdirectory.
INPUT_SEARCH_DEPTH = 5


def find_input(name, root=None):
    """First existing copy of `name` under /kaggle/input, or None.

    Kaggle derives a Dataset's mount path from its title and owner, so the path
    cannot be hardcoded and still survive a rename. Search instead, shallowest
    match first, so a top-level copy beats one buried in some other input.
    """
    base = Path(root) if root is not None else KAGGLE_ROOT / "input"
    if not base.is_dir():
        return None
    for depth in range(INPUT_SEARCH_DEPTH + 1):
        for hit in sorted(base.glob("/".join(["*"] * depth + [name]))):
            if hit.is_file():
                return hit
    return None


def _competition_dir():
    """Directory holding train.csv / test.csv / sample_submission.csv.

    Layouts seen in the wild: /kaggle/input/<slug>/ for most competitions,
    /kaggle/input/competitions/<slug>/ for this one. Try both, then fall back to
    a search keyed on train.csv + test.csv appearing together -- a Dataset that
    happens to contain a stray train.csv should not win.
    """
    for d in (KAGGLE_ROOT / "input" / "competitions" / "grid-up-datathon",
              KAGGLE_ROOT / "input" / "grid-up-datathon"):
        if (d / "train.csv").is_file():
            return d
    hit = find_input("train.csv")
    if hit is not None and (hit.parent / "test.csv").is_file():
        return hit.parent
    return None


_COMP = _competition_dir() if ON_KAGGLE else None

RAW = _COMP if _COMP is not None else ROOT / "data" / "raw"

# Outside data shipped WITH the repository (read-only): the Open-Meteo weather
# panel, CC BY 4.0 -- see data/external/README.md. Off-repo on Kaggle this path
# does not exist and weather.py falls through to the attached Dataset.
EXTERNAL = ROOT / "data" / "external"

# /kaggle/input is read-only. Everything we generate goes to /kaggle/working.
_WRITE_ROOT = (KAGGLE_ROOT / "working") if ON_KAGGLE else ROOT
INTERIM = _WRITE_ROOT / "data" / "interim"
PROCESSED = _WRITE_ROOT / "data" / "processed"
MODELS = _WRITE_ROOT / "models"
SUBS = _WRITE_ROOT / "submissions"
FIGS = _WRITE_ROOT / "reports" / "figures"

TRAIN_CSV = RAW / "train.csv"
TEST_CSV = RAW / "test.csv"
SAMPLE_SUB = RAW / "sample_submission.csv"

if ON_KAGGLE and _COMP is None:
    raise FileNotFoundError(
        f"Competition data not found under {KAGGLE_ROOT / 'input'}. Attach the "
        "'grid-up-datathon' competition to this notebook (Add Input -> "
        "Competitions). Looked for train.csv + test.csv in the same directory."
    )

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
