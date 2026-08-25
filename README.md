# GDZ Elektrik Datathon

Forecast daily electricity consumption per transformer for **2026-04-01 →
2026-07-31** (122 days) from history spanning 2025-01-01 → 2026-03-31.
Metric: **RMSLE** (lower is better, negatives count as 0).

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install pandas numpy pyarrow lightgbm scikit-learn scipy matplotlib

.venv/bin/python src/data.py                        # cache parquet
.venv/bin/python src/baseline.py                    # naive reference
.venv/bin/python src/train.py --fold dec_mar_2026   # validate
.venv/bin/python src/train.py --full --tag v1       # submission
.venv/bin/python src/check_submission.py submissions/sub_lgb_v1.csv
```

## Where to look

| | |
|---|---|
| **What to do next** | [NEXT-STEPS.md](NEXT-STEPS.md) |
| Data facts & numbers | [docs/EDA-FINDINGS.md](docs/EDA-FINDINGS.md) |
| Approach & validation design | [docs/MODELING-PLAN.md](docs/MODELING-PLAN.md) |
| Rules for changing model code | [CLAUDE.md](CLAUDE.md) |

## Current result

Primary fold (`dec_mar_2026`), LightGBM, untuned:

| | RMSLE |
|---|---|
| naive seasonal baseline | 1.197 |
| **LightGBM** | **1.037** |

## Three things that will cost you if forgotten

1. **122 blind days** — no actuals arrive during the test window, so lag
   features are useless and training features must be frozen at a cutoff
   *before* each row. See `src/samples.py`.
2. **29% of test meters are unseen.** They carry ~2× the error. The `tanim` ID
   prefix (substation hierarchy) is the best signal for them.
3. **No Apr–Jul validation fold exists**, so CV is blind to the summer ramp that
   dominates the test window. Check the predicted monthly profile by hand.
