# Notebook generators

The two shipped notebooks are **generated**, not hand-written JSON:

```bash
.venv/bin/python notebooks/_gen/build_jury.py     # -> submission/01-gdz-forecast.ipynb
.venv/bin/python notebooks/_gen/build_kaggle.py   # -> kaggle/01-submission.ipynb
```

Both write from any working directory and overwrite in place. The jury notebook
is generated with `install_source(..., embed=False)`: it imports the repository's
real `src/` so there is no unreadable base64 cell on GitHub. Re-execute it after
regenerating to restore stored outputs:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  notebooks/submission/01-gdz-forecast.ipynb
```

## Self-contained code, attached data (Kaggle notebook)

The Kaggle notebook must run with **no Utility Script and no Internet toggle**.
So `_common.py` builds a deterministic zip of every `src/` module the notebook
transitively imports, base64s it into the first cell, and the notebook unpacks
it to `/kaggle/working` at run time behind a sha256 check.

The weather panel is **not** in that bundle. `install_source()` takes a
`weather=` flag that would add the four `data/interim/weather_*.parquet` files,
and both builders pass `weather=False`: 1.4 MB of parquet base64s to ~1.8 MB of
cell source, which pushes the `.ipynb` past what Kaggle's editor loads
comfortably and makes every regeneration a 2 MB diff. The panel ships as a
Kaggle Dataset instead — see `notebooks/README.md` for the attach step. Flip the
flag back only if the upload path stops being available; the code path still
works.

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
