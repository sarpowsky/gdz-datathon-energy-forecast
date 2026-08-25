# Notebook generators

The two shipped notebooks are **generated**, not hand-written JSON:

```bash
.venv/bin/python notebooks/_gen/build_jury.py     # -> submission/01-gdz-forecast.ipynb
.venv/bin/python notebooks/_gen/build_kaggle.py   # -> kaggle/01-submission.ipynb
```

Both write from any working directory and overwrite in place.

## Self-contained by construction

Each notebook must run on Kaggle with **nothing attached but the competition** —
no Utility Script, no extra Dataset, no Internet toggle. So `_common.py` builds a
deterministic zip of

- every `src/` module the notebook transitively imports, and
- `data/interim/weather_daily.parquet` + `weather_clim.parquet`,

base64s it into the first cell, and the notebook unpacks it to `/kaggle/working`
at run time behind a sha256 check. That is why the `.ipynb` files are ~800 KB.

The module list is **computed**, not hand-maintained: `closure()` follows imports
from the modules each notebook names in `NEEDS`. Add an import inside `src/` and
the next regeneration picks it up. Hand-listing was the alternative, and it fails
silently — the notebook only breaks once it is on Kaggle.

Off Kaggle the notebooks import the real `src/` instead of the embedded copy, so
running one locally tests live code rather than a stale snapshot. Each notebook
asserts which one it loaded and prints the path.

**Regenerate after touching `src/` or the weather cache.** Nothing detects a
stale bundle at import time; the notebook will happily run last week's code.

## Testing the Kaggle path without Kaggle

`GDZ_KAGGLE_ROOT` redirects every `/kaggle/...` lookup — in `src/config.py` and in
the notebooks' install cell — at a fake tree:

```bash
FK=/tmp/fakekaggle
mkdir -p $FK/input/competitions/grid-up-datathon $FK/working
for f in train.csv test.csv sample_submission.csv; do
  ln -s "$PWD/data/raw/$f" $FK/input/competitions/grid-up-datathon/$f
done
cd $FK/working && GDZ_KAGGLE_ROOT=$FK ../../.venv/bin/python your_runner.py
```

It defaults to `/kaggle`, so real Kaggle behaviour is untouched. This exists
because the first Kaggle run failed on `ModuleNotFoundError: config` — a failure
mode that was invisible locally and is now reproducible in seconds.
