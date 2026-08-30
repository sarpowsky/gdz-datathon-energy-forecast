# Notebooks

Two audiences, two directories. They are not drafts of each other — they are
judged by different people against different criteria, and the competition
scores **both**.

## `kaggle/` — evaluated by Kaggle

The notebook that runs on Kaggle and produces the leaderboard CSV. Judged only
by RMSLE on the private leaderboard, so it is optimised for *running correctly
in Kaggle's environment*, not for being read.

Runs on Kaggle with **two inputs attached** — no Utility Script, no Internet.
The `src/` modules are embedded in the notebook itself and unpacked to
`/kaggle/working` by the first cell (see `_gen/README.md`); the weather panel is
**not** embedded and comes from an attached Dataset.

| input | how |
|---|---|
| competition | Add Input → Competitions → `grid-up-datathon` (mounts at `/kaggle/input/competitions/grid-up-datathon`) |
| weather panel | Add Input → Datasets → **gdz-weather-panel** — the four parquet files from `data/interim/`, staged for upload in `data/processed/kaggle-weather-panel/` |

Then press Run All. `config.find_input()` searches `/kaggle/input` by filename
to a depth of `config.INPUT_SEARCH_DEPTH` (5), so the Dataset's slug and mount
path do not matter — only that the four files are in it. The depth is what
matters: Kaggle nests Datasets by owner
(`input/datasets/<owner>/<slug>/<file>`), and a search two levels deep misses a
correctly attached Dataset while reporting it as not attached. With no Dataset attached the notebook falls through to
`weather.build()`, which needs Internet ON and reliably trips Open-Meteo's free
quota (HTTP 429) part-way through; the download is not worth attempting.

Runtime and memory limits still apply; the full fit builds ~3.5M training rows.

## `submission/` — ready to be submitted

The polished notebook shared with Coderspace, GDZ Elektrik and ADM Elektrik if
we land in the private-leaderboard top 20, and the basis for the jury
presentation. Per `docs/evaluation.md` this is a **scored component**, not
paperwork: notebook review decides which ~10 teams present to the jury.

Optimised for a human reader. What earns marks here:

- The reasoning, stated explicitly — why RMSLE implies log-space L2, why no
  short lags are usable, why the `tanim` prefix is the cold-start lever.
- The leakage argument and its evidence (`src/check_leakage.py`).
- External data declared in a credits section — **mandatory**. Copy
  `docs/EXTERNAL-DATA.md` §1 verbatim.
- Honest limitations: the unvalidatable cooling response, the residual
  under-ramp, the observed-vs-forecast weather caveat.

Charts and narrative belong here. Hyperparameter sweeps and dead ends do not —
summarise them.

## Running these

**The `.venv` has no Jupyter.** Install a kernel once:

```bash
.venv/bin/pip install jupyterlab ipykernel
```

Run them from anywhere inside the repo — the bootstrap cell walks up from the
working directory looking for `src/config.py`, and off Kaggle it deliberately
prefers the real `src/` over the copy embedded in the notebook.

**Neither notebook ships with stored outputs.** Run once and save before
handing anything over — a jury notebook with empty cells reads as untested.
Timings on this machine:

| notebook | runtime |
|---|---|
| `submission/01-gdz-forecast.ipynb` | ~6 s (all 9 code cells) |
| `kaggle/01-submission.ipynb` | ~25 min (full leakage suite + full fit) |

Both notebooks run the **full** leakage suite — it takes ~35 s, so there was no
reason to keep the `--fast` subsample in the jury notebook. `--fast` still exists
in `check_leakage.py` for tight iteration loops.

## Naming

`NN-topic.ipynb`, zero-padded, so they sort in reading order:
`01-eda.ipynb`, `02-features.ipynb`, `03-model.ipynb`.

## Language

Both notebooks are written in **Turkish** — markdown, chart titles, axis labels
and every `print` string. The jury is GDZ/ADM staff and the competition is
Turkish, so the deliverable is Turkish.

`src/` and `docs/` stay in **English**: identifiers, docstrings and comments
there are engineering code, not the deliverable. Two consequences worth knowing
before a jury reads the notebook:

- `src/check_leakage.py` prints its PASS/FAIL lines in English, and the jury
  notebook §5 shows that output live. If mixed-language output bothers you, the
  fix is to translate that one script's print strings — nothing else in `src/`
  surfaces in a notebook.
- Numbers in prose use Turkish convention (`2.024`, `0,107`); numbers printed by
  code use Python's default (`2,024`, `0.107`). Normal for a data notebook —
  pandas and LightGBM format the same way — but it is a deliberate choice, not
  an oversight.

Regenerating: both notebooks are produced by `notebooks/_gen/build_*.py`, not
hand-edited JSON — see `_gen/README.md`.
