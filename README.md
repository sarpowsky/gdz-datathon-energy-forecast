# Grid Up Datathon — Transformer-Level Electricity Demand Forecasting

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM 4.7](https://img.shields.io/badge/LightGBM-4.7-2a78d6)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Kaggle private LB](https://img.shields.io/badge/Kaggle%20private%20LB-91%20of%20493%20teams-13223f)](https://www.kaggle.com/competitions/grid-up-datathon/leaderboard)

**Result (competition closed): 91st of 493 teams on the private leaderboard —
RMSLE 1.03576.** Public leaderboard: 1.03996 (98th). The task was to forecast
daily electricity consumption for **7,036 transformers over 122 blind days**
(2026-04-01 → 2026-07-31) from history ending 2026-03-31, scored by RMSLE.

This repository contains the complete, reproducible solution, the technical
reasoning behind it, and an honest record of what worked and what did not. It
demonstrates end-to-end data-science work: EDA → causal hypothesis testing →
leakage-safe feature engineering → model selection under uncertainty →
reproducible delivery.

## 🇹🇷 Türkçe özet

GDZ Elektrik & ADM Elektrik **Grid Up Datathon** (Kaggle `grid-up-datathon`)
yarışmasında 7.036 trafo için 122 günlük (2026-04-01 → 2026-07-31) günlük
elektrik tüketimi tahmini yaptım. **Özel liderlik tablosunda 493 takım arasında
91. oldum (RMSLE 1,03576)**; genel liderlik tablosunda 1,03996 ile 98. sıradaydım.

- **Model:** `log1p(tuketim)` hedefi üzerinde L2 amaçlı LightGBM, 5 tohumun
  log-uzayı ortalaması, 3000 tur; 165 öznitelik.
- **En önemli kısıt:** 122 günlük kör ufuk. Hiçbir gecikmeli (lag) öznitelik
  kullanılamaz; her eğitim satırının öznitelikleri kendi tarihinden **önceki**
  bir kesim tarihinde dondurulur (`src/samples.py`). Başlangıçta bu kuralı
  ihlal eden model eğitimde mükemmel görünüp RMSLE 2,19 aldı (naif 1,04) —
  sızıntı disiplini projenin merkezinde.
- **Soğuk başlangıç:** Test trafolarının %29'u (satırların %22'si) hiç
  görülmemiş; hatalı satırların %60–70'i buradan geliyor. Çözüm, aktif filo
  üzerinden fit edilen ampirik-Bayes önseli ve soğuk satırları modelden
  yönlendirmek.
- **Alan bulgusu:** Yaz rampasını klima değil **sulama** sürüyor; bölge bazında
  rampa büyüklüğü yağış tepkisiyle −0,45, soğutma tepkisiyle yalnızca +0,15
  korelasyonlu. Open-Meteo ERA5 hava verisi ve Türkiye resmî tatil takvimi dış
  öznitelik olarak (sızıntısız) eklendi; kaynakça defterde beyan edildi.
- **Deney disiplini:** 11 yüklemenin her birinde skor gelmeden önce beklenti
  yazıldı; fold→liderlik tablosu aktarım kuralı ve hata analizi
  `docs/LEDGER.md` içinde.
- **Yeniden üretim:** `.venv/bin/python src/reproduce.py` final gönderimi
  baştan üretir (~35–45 dk, ~10 GB boş bellek). Jüri defteri Türkçe ve
  çalıştırılmış çıktılarıyla depoda: `notebooks/submission/01-gdz-forecast.ipynb`.

İngilizce ayrıntılı anlatım aşağıdadır.

## Results

| | Value |
|---|---|
| Competition | Grid Up Datathon — GDZ Elektrik & ADM Elektrik × Coderspace (Kaggle `grid-up-datathon`) |
| Task | Daily `tuketim` per transformer (`tanim`), 2026-04-01 → 2026-07-31 (122 days) |
| Metric | RMSLE (lower is better; negatives score as 0) |
| **Private leaderboard** | **1.03576 — 91st of 493 teams** |
| Public leaderboard | 1.03996 — 98th |
| Final recipe | Upload #11: LightGBM, `log1p` target, 5-seed log-space average, 3000 rounds |
| Naive seasonal baseline (primary fold) | 1.179 (`src/baseline.py`, `dec_mar_2026`) |

The private score came from **upload #11** (`ROUNDS = 3000`). #10 (`ROUNDS =
2000`) scored 1.03992 public; its private score was not recorded, and the two
are 0.016σ apart on the public board, so #11 is **the arm that produced the
result**, not a proven better arm. `docs/LEDGER.md` has the full audit trail.

![Eleven uploads and their public RMSLE](docs/img/leaderboard-journey.png)

## The problem

- **Train:** 1,226,237 rows · 5,344 meters · 2025-01-01 → 2026-03-31 (455 days).
- **Test:** 714,688 rows · 7,036 meters · 2026-04-01 → 2026-07-31 (122 days).
- **122 blind days:** no actuals arrive during the test window. Every
  meter-level signal must be frozen at 2026-03-31. Short lags (`lag1`, rolling
  means ending in the horizon) are unusable — they look excellent in a careless
  backtest and score nothing.
- **Extreme-tailed target:** spans five orders of magnitude (0 → 50.4M kWh),
  4.7% exact zeros. Per-meter month-to-month correlation is 0.98 in `log1p`
  space versus 0.745 raw — so all modelling and aggregation happen in log space.
- **Cold start:** 2,024 test meters (28.8% of meters, 22.2% of test rows) have
  never been seen in training. They are commissioned mid-window (1,278 on
  2026-05-11) and carry 60–70% of the squared error.
- **Summer ramp:** July mean consumption is 2.7× May, and the test window climbs
  right up that gradient. There is no Apr–Jul validation fold in the data.

![Target distribution in raw and log space](docs/img/target-log-scale.png)

![Monthly consumption profile and the Apr–Jul test window](docs/img/monthly-ramp.png)

## Approach

![Solution architecture](docs/img/architecture-en.png)

1. **Metric-aligned objective.** RMSLE is RMSE on `log1p(y)`, so training
   LightGBM with an L2 objective on `log1p(tuketim)` optimises the competition
   metric directly. Predictions are `expm1`-transformed and clipped at 0.
2. **Rolling-origin training — no leakage.** `src/samples.py` emits one feature
   block per rolling cutoff: features are frozen at cutoff `t`, targets come
   from `(t, t+122]`, and blocks are stacked. Every training row sees the same
   shape of design matrix the real horizon will provide. (`features.build()`
   raises if `hist` reaches past the cutoff or the frame starts at/before it.)
3. **Cold-start handling.** Features carry meter level, shape, health, group
   hierarchy priors and seasonal indices in log space. Rows with no history are
   routed to a nested empirical-Bayes prior fitted on the **active fleet**
   (`PRIOR_ACTIVE_DAYS = 91`), since the boosted model is worse than its own
   input `lvl_est` on cold rows. `COLD_PRIOR = 0.0` is a post-processing route;
   training and feature calibration are untouched.
4. **Exogenous weather and calendar.** Open-Meteo ERA5 weather (temperature,
   precipitation, FAO-56 ET0, root-zone soil moisture) and the Turkish working
   holiday calendar are pure functions of district/date — joined exogenously and
   declared in the notebook's credits section. They let the model supply the
   summer ramp instead of extrapolating it from calendar sines.
5. **Seed variance reduction.** `feature_fraction = 0.7` makes a fit seed-sensitive
   (per-row across-seed sd 0.0701 on warm rows). Averaging 5 seeds in log space
   is the optimal point estimate under RMSLE; cold rows are deterministic and
   contribute zero variance.
6. **Final configuration (`src/recipe.py`).** `num_leaves=31`,
   `min_data_in_leaf=100`, `learning_rate=0.02`, `feature_fraction=0.7`,
   `FEATURES="agrilite"`, `ROUNDS=3000`, `SEEDS=(42, 7, 1337, 2024, 99)`,
   `COLD_PRIOR=0.0`. The training notebook and `src/reproduce.py` both read
   these constants from the same module.

## What the analysis found

- **A real leakage trap, caught empirically.** The first pipeline built
  features once at a single cutoff and trained on earlier rows; a meter's own
  future fed its mean and month profile. Training looked excellent, validation
  scored **RMSLE 2.19 — worse than doing nothing (naive 1.04)**. The fix is
  structural (`src/samples.py`), and `src/check_leakage.py` now runs 13
  mechanical checks across 6 groups, including future-blindness (corrupt every
  post-cutoff target and require bit-identical features) and exogeneity of
  `w_*`/`c_*` columns.
- **The strongest EDA finding did not survive its own use.** In-sample on warm
  meters, `tanim[:6] + guc` had R²=0.594; measured out-of-sample on genuinely
  cold meters, `tanim_p6` was the weakest grouping (R² 0.031) while `guc` alone
  was strongest (0.138). Parent-anchored empirical-Bayes shrinkage
  (`guc → ilce×guc → tanim_p6`) raised cold R² 0.040 → 0.151.
- **The summer ramp is irrigation, not air conditioning.** District-level
  correlation between the Jul/Apr ramp and the rainfall response is **−0.45**
  versus **+0.15** for cooling degree-days; the steepest rampers are the Küçük
  Menderes and Gediz irrigation basins, while coastal-urban İzmir is flat. Root-zone
  soil moisture was added as the exogenous driver.
- **Seed lottery was bigger than the last three uploads.** Single-fit seed sd
  was 0.0701; two single-seed submissions differ by RMS of 0.0991 log units,
  while the 5-seed average moved the board by −0.00220. The final recipe ships
  the 5-seed log-space average.
- **Fold-to-leaderboard transfer is not automatic.** Two well-supported CV
  results reversed on the leaderboard: the α=0.7 naive blend (a
  `m_month_dev` coverage artefact; cost +0.0235) and dropping cold rows from
  training (+0.0086). Every upload's expected effect was written down **before**
  scoring; the ledger records the classification rule (model-free evidence,
  measurable mechanism at the real cutoff, interpolation rather than
  extrapolation) and its 8/8 record — including a prevention where it stopped an
  upload before submission.

More detail: [docs/EDA-FINDINGS.md](docs/EDA-FINDINGS.md),
[docs/MODELING-PLAN.md](docs/MODELING-PLAN.md),
[docs/EXTERNAL-DATA.md](docs/EXTERNAL-DATA.md), and the full
[docs/LEDGER.md](docs/LEDGER.md).

## What did not work (and was reverted)

| Move | Result | Why |
|---|---|---|
| 31 leaves / 800 rounds + naive blend α=0.7 (#2) | 1.09317 (worse) | Capacity cut + blend artifact |
| Full agronomic block (#4) | 1.06807 | No measurable gain over `agrilite` |
| Drop cold rows from training (#7) | 1.05094 (worse) | Sign reversed at the real cutoff |
| Boundary shift (#9) | 1.04214 | 0.008σ; inside noise |
| ROUNDS 2000 → 3000 (#11) | 1.03996 public | Flat over [2000, 3000]; kept because #11 produced the private score |
| Blend α=0.7, `--min-hist 89`, `--cold-seas 1.35` | Reverted / withdrawn | Failed transfer or readability gates |

## Validation & leakage safety

| Fold | Cutoff | Window | Role |
|---|---|---|---|
| `dec_mar_2026` | 2025-11-30 | Dec–Mar (121d) | **Primary** — most history, closest meter population; wrong season |
| `sep_dec_2025` | 2025-08-31 | Sep–Dec | Stability check |
| `aug_sep_2025` | 2025-07-31 | Aug–Sep (61d) | Only fold with a summer inside history *and* a hot validation window |

There is no Apr–Jul fold and there cannot be one: a 2025-03-31 cutoff leaves
<90 days of history, too thin for meter aggregates. Mitigations are explicit:
weather-adjusted ramp diagnostics (`src/season_check.py`), `n`-fold stability
checks, and the public leaderboard ledger.

Run before any submission:

```bash
.venv/bin/python src/check_leakage.py      # 13 mechanical leakage checks, 6 groups
.venv/bin/python src/check_submission.py submissions/sub_final.csv
.venv/bin/python src/season_check.py submissions/sub_final.csv
```

## Reproducing the final submission

Requirements: Python 3.12 and `requirements.txt` (pinned to the versions the
result was produced with). The competition data is **not** redistributed —
download it from Kaggle into `data/raw/` following
[data/raw/README.md](data/raw/README.md). The weather panel ships in
`data/external/` under CC BY 4.0.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# after placing train.csv, test.csv, sample_submission.csv under data/raw/
.venv/bin/python src/data.py                 # parquet cache
.venv/bin/python src/check_leakage.py        # leakage gate
.venv/bin/python src/reproduce.py            # -> submissions/sub_final.csv
```

`src/reproduce.py` runs the same steps and constants as the Kaggle notebook
(`notebooks/kaggle/01-submission.ipynb`): 5 seeds × 3000 rounds, 165 features,
~3.54M training rows. Plan for **~10 GB free memory** and **~35–45 minutes on
16 cores**; close other heavy applications if running on a 16 GB laptop.
`--frames-only` stops after building the design matrices. The notebook and the
CLI share `src/recipe.py`, and a measured cross-check on a 25% subsample showed
both produce bit-identical design matrices (166/166 column hashes) and
predictions differing by ≤4.4e-16 from LightGBM thread accumulation.

The naive reference is `.venv/bin/python src/baseline.py`. Aggregate README
figures can be rebuilt with `.venv/bin/python analysis/make_readme_figures.py`.

## Notebooks

Both notebooks are generated from `notebooks/_gen/build_*.py`, not hand-edited:

- **[notebooks/submission/01-gdz-forecast.ipynb](notebooks/submission/01-gdz-forecast.ipynb)**
  — the human-readable Turkish jury notebook with executed outputs and charts.
  It imports the repository's `src/` directly and runs in ~1 minute.
- **[notebooks/kaggle/01-submission.ipynb](notebooks/kaggle/01-submission.ipynb)**
  — the self-contained Kaggle scoring notebook. It embeds the `src/` modules as
  a sha256-checked base64 bundle and reads the weather panel from an attached
  Kaggle Dataset (`gdz-weather-panel`). It took ~40–45 minutes for the full fit.
  Also available on Kaggle under the competition's
  [Code page](https://www.kaggle.com/competitions/grid-up-datathon/code).

See [notebooks/README.md](notebooks/README.md) for inputs, timings and
regeneration instructions.

## Repository layout

```
├── README.md
├── LICENSE                    # MIT (code); weather data is CC BY 4.0
├── requirements.txt           # pinned pipeline dependencies
├── requirements-notebooks.txt # jupyterlab / ipykernel / nbconvert
├── src/
│   ├── config.py              # paths, calendar constants, metric, folds
│   ├── data.py                # loading, dtype normalisation, location parsing
│   ├── features.py            # build(hist, frame, cutoff) -> design matrix
│   ├── samples.py             # rolling-origin training-set builder (anti-leakage layer)
│   ├── validation.py          # fold definitions
│   ├── recipe.py              # final recipe: single source of truth (#11)
│   ├── reproduce.py           # CLI reproduction -> submissions/sub_final.csv
│   ├── train.py               # experiment harness (--fold | --full)
│   ├── baseline.py            # naive seasonal baseline
│   ├── check_leakage.py       # mechanical leakage tests
│   ├── check_submission.py    # submission format/coverage gate
│   ├── season_check.py        # weather-adjusted summer-ramp diagnostic
│   ├── weather.py             # Open-Meteo ERA5 fetch/cache + weather features
│   ├── calendar_tr.py         # Turkish working/holiday calendar
│   ├── geo.py                 # 47 district coordinates
│   ├── metrics.py             # RMSLE + diagnostics
│   └── viz.py                 # shared chart styling
├── notebooks/
│   ├── submission/01-gdz-forecast.ipynb   # executed Turkish jury notebook
│   ├── kaggle/01-submission.ipynb          # self-contained Kaggle notebook
│   └── _gen/                               # notebook generators
├── data/
│   ├── raw/        # download instructions only; competition CSVs are not committed
│   ├── external/   # 4 weather parquet files (CC BY 4.0) + attribution
│   ├── interim/    # generated parquet cache (gitignored)
│   └── processed/  # staged Kaggle weather Dataset input
├── analysis/       # exploratory analyses, checks and README figure script
├── docs/           # EDA, modeling plan, external data, ledger, evaluation
└── submissions/    # generated predictions (gitignored)
```

## Documentation

| Document | Contents |
|---|---|
| [docs/EDA-FINDINGS.md](docs/EDA-FINDINGS.md) | Target shape, cold-start share, hierarchy finding and its correction, seasonality, ragged series |
| [docs/MODELING-PLAN.md](docs/MODELING-PLAN.md) | Problem framing, validation risk, feature groups, modeling history |
| [docs/EXTERNAL-DATA.md](docs/EXTERNAL-DATA.md) | External-data declaration, irrigation-vs-cooling evidence, honesty caveats |
| [docs/LEDGER.md](docs/LEDGER.md) | Every upload, pre-registered prediction, post-mortem, transfer rule, final standing |
| [docs/evaluation.md](docs/evaluation.md) | Competition metric and scoring process summary |
| [notebooks/README.md](notebooks/README.md) | Notebook audiences, inputs, runtimes, regeneration |
| [data/raw/README.md](data/raw/README.md) | How to download the competition data (not redistributed) |
| [data/external/README.md](data/external/README.md) | Weather panel schema, source and licence |

## External data & credits

Declared as required by the competition rules:

- **Weather:** Open-Meteo Historical Weather API (<https://open-meteo.com/>) —
  ERA5 / ERA5-Land reanalysis from the Copernicus Climate Change Service (C3S),
  ECMWF, licensed **CC BY 4.0**. Daily district weather plus 2015–2024 climate
  normals; four parquet files ship in `data/external/`.
- **Turkish public-holiday calendar:** 2025–2026 official holidays, eve
  half-days and administrative-leave bridges compiled from public sources and
  encoded in `src/calendar_tr.py`.
- **District coordinates:** hand-compiled district centres in `src/geo.py`
  (WGS84).
- No scraping from sites that prohibit it, no paid or licence-restricted data.

## Limitations (stated honestly)

- The **Apr–Jul summer ramp is never directly validated**; predicted monthly
  profiles are checked against a weather-adjusted expectation, and a residual
  under-ramp remains the largest known open bias.
- The final model uses **observed** 2026 weather (allowed and declared here);
  a deployed forecasting system would have forecast weather instead.
- Cold-start meters still carry most of the remaining squared error; an oracle
  cold-level estimator would be worth far more than any residual feature work.
- The private standing (91st of 493) was outside the top-20 notebook-review cut;
  the top-20 jury process did not apply to this entry.

## License & disclaimer

Code in this repository is **MIT-licensed** — see [LICENSE](LICENSE). The
weather parquet files in `data/external/` are **CC BY 4.0** (Open-Meteo /
ERA5, C3S-ECMWF). The competition data is not included and must not be
redistributed; download it from Kaggle.

This is an independent competition entry and is not affiliated with GDZ
Elektrik, ADM Elektrik, Coderspace or Kaggle.
