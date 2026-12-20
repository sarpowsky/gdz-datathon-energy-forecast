# Notebooks

Two audiences, two directories. They are not drafts of each other — they are
judged by different people against different criteria.

Final result: **91st of 493 teams on the private leaderboard** (RMSLE 1.03576;
public 1.03996, 98th). The competition is closed; see `docs/LEDGER.md`.

## `submission/` — the human-readable notebook

The executed Turkish jury notebook, stored **with its outputs and charts** so
it reads properly on GitHub:
[`01-gdz-forecast.ipynb`](submission/01-gdz-forecast.ipynb).

It explains the reasoning explicitly: why RMSLE implies log-space L2, why no
short lags are usable, why the `tanim` prefix hierarchy turned out weaker than
expected out of sample, what cold start costs, why the summer ramp is irrigation
rather than air conditioning, and how the leak tests work. External data is
declared in its credits section (§9, verbatim from `docs/EXTERNAL-DATA.md`).
Limitations are stated rather than hidden.

It imports the repository's real `src/` directly — there is no embedded 70 KB
base64 bundle. Run it from anywhere inside the repository after installing
`requirements.txt` and `requirements-notebooks.txt` and downloading the
competition data into `data/raw/` (`data/raw/README.md`). The weather panel is
already in `data/external/`.

## `kaggle/` — the self-contained scoring notebook

[`01-submission.ipynb`](kaggle/01-submission.ipynb) runs on Kaggle and produces
the leaderboard CSV. It is optimised for *running correctly in Kaggle's
environment*, not for being read.

The `src/` modules are embedded in the notebook itself as a sha256-checked
base64 bundle and unpacked to `/kaggle/working` by the first cell (see
`_gen/README.md`). The weather panel is **not** embedded; it comes from an
attached Dataset:

| input | how |
|---|---|
| competition | Add Input → Competitions → `grid-up-datathon` (mounts at `/kaggle/input/competitions/grid-up-datathon`) |
| weather panel | Add Input → Datasets → **gdz-weather-panel** — the four parquet files from `data/external/` (also staged in `data/processed/kaggle-weather-panel/` for upload) |

Then press Run All. `config.find_input()` searches `/kaggle/input` by filename
to depth `config.INPUT_SEARCH_DEPTH` (5), so the Dataset's slug and mount path
do not matter — only that the four files are in it. With no Dataset attached the
notebook falls through to `weather.build()`, which needs Internet ON and
reliably trips Open-Meteo's free quota (HTTP 429) part-way through.

Runtime and memory limits still apply; the full fit builds ~3.5M training rows
and takes ~40–45 minutes for 5 seeds × 3000 rounds.

## Running and regenerating

The `.venv` pipeline does not need Jupyter; install the notebook extras once:

```bash
.venv/bin/pip install -r requirements-notebooks.txt
```

Both notebooks are generated from `notebooks/_gen/build_*.py`, not hand-edited
JSON:

```bash
.venv/bin/python notebooks/_gen/build_jury.py     # -> submission/01-gdz-forecast.ipynb
.venv/bin/python notebooks/_gen/build_kaggle.py   # -> kaggle/01-submission.ipynb
```

Regenerating `build_jury.py` strips the stored outputs; re-execute it to restore
them before committing:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  notebooks/submission/01-gdz-forecast.ipynb
```

Measured runtimes on this machine:

| notebook | runtime |
|---|---|
| `submission/01-gdz-forecast.ipynb` | ~1 min (14 code cells, including the full leakage suite) |
| `kaggle/01-submission.ipynb` | ~40–45 min (full leakage suite + 5-seed fit) |

Both notebooks run the **full** leakage suite; `check_leakage.py --fast` still
exists for tight iteration loops.

## Naming and language

`NN-topic.ipynb`, zero-padded, so they sort in reading order. Both notebooks are
written in **Turkish** — markdown, chart titles, axis labels and every `print`
string — because the jury is GDZ/ADM staff and the competition is Turkish.
`src/` and `docs/` stay in **English**: identifiers, docstrings and comments
there are engineering code, not the deliverable.
