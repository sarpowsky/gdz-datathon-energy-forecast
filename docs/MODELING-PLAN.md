# Modeling Plan

## Framing

Not a classical per-series forecasting problem (5,344 short, ragged series —
too few points each for ARIMA/Prophet per meter, and 29% of test meters have no
series at all). Frame it as **global tabular regression on `log1p(tuketim)`**,
one row per (meter, day), with meter identity carried by aggregate features
rather than an ID embedding.

Target: `log1p(tuketim)`, L2 objective. The official metric is **RMSLE**
(confirmed, `docs/evaluation.md`), so this trains the competition objective
directly — and it matches the log-space correlation structure in EDA (§2).
Only post-processing needed: clip predictions at 0.

## The one rule that governs correctness

> **A training row's features must be frozen at a cutoff strictly before that
> row's date.**

Because the horizon is 122 blind days, at test time every meter feature is
computed from data ending 2026-03-31. Training rows must live under the same
constraint. Building features once at a single cutoff and training on earlier
rows leaks the target — a meter's own value feeds its own mean and month
profile.

**This was caught empirically, not theoretically.** The first pipeline did
exactly that: `m_month_lt` dominated importance, training looked excellent,
and validation early-stopped at iteration 2 with RMSLE 2.19 — *worse than
doing nothing* (naive 1.04). `src/samples.py` now emits one feature block per
rolling cutoff and stacks them; `max_target_date` walls training targets off
from the validation window. Do not bypass it.

## Validation design

| fold | cutoff | window | why |
|---|---|---|---|
| `dec_mar_2026` | 2025-11-30 | Dec 1 – Mar 31 (121d) | **primary** — latest possible blind window, most history, meter population closest to test |
| `sep_dec_2025` | 2025-08-31 | Sep 1 – Dec 31 | stability check only |

### Validation risk — read this before trusting any score

**There is no Apr–Jul validation fold, and there cannot be one.** Validating on
Apr–Jul 2025 needs a 2025-03-31 cutoff, which leaves <90 days of history —
too thin to build the meter aggregates the model runs on. So *the summer ramp
is never validated directly*, and July is where the test window peaks (§4).

Mitigations, in order of value:
1. Weight/monitor the seasonal features (`s_ilce`, `s_guc`, `s_global`,
   `m_month_dev`) separately — they carry the ramp, and a fold that never sees
   summer cannot tell you they are wrong.
2. Sanity-check the final submission's **monthly mean profile** against Apr–Jul
   2025 actuals. If predicted July ≉ 2.5–2.8× predicted May, the model has
   flattened the season regardless of what CV says.
3. Prefer a model that is only modestly better on CV but has a correct seasonal
   shape over one that wins CV with a flat profile — but note
   that "flat" must be judged on the AGGREGATE monthly profile, not the
   per-meter one. The optimal shrinkage of a meter's own month deviation is
   ~0.14 year over year, so a model that keeps ~11% of it is close to right and
   is not being timid.

Also note CV under-represents cold start (14% of validation rows vs **22%** of
test rows). `--simulate-cold` did this by hiding a random meter slice from
history; **retired 2026-08-28** — it never made those meters cold for the model
(they stayed in the rolling training blocks) and it moved every group prior for
warm rows too. See `src/validation.py`. Cold-start behaviour is now tuned with a
model-free evaluation: fit the prior on history only, score it on the meters
that genuinely first appear in the next 122 days, at five cutoffs.

## Feature groups (`src/features.py`)

The original 80 internal features. The final matrix has 165 columns once the
external weather and calendar blocks are added (`docs/EXTERNAL-DATA.md`).

1. **Calendar** — month, dow, doy, week, weekend, Turkish holidays (Ramazan /
   Kurban Bayramı dates for 2025–26 are hardcoded), `days_ahead`, sin/cos of
   annual and weekly angle.
2. **Meter level (log space)** — mean/median/std/min/max overall and over
   trailing 7/28/91/182/365-day windows, plus `m_trend_*` (recent minus long-run).
3. **Meter shape** — per-meter month and day-of-week profiles expressed as
   *deviations from that meter's own mean*, so they transfer to unseen months.
4. **Meter health** — `m_n_obs`, `m_age_days`, `m_stale_days`, `m_coverage`,
   `m_zero_frac`. These matter given ragged series (§6).
5. **Hierarchy priors** — smoothed group means of log level over `guc`, `ilce`,
   `tanim_p4/p5/p6`, `tanim_p6×guc`, `ilce×guc` (smoothing k=10 meters). Computed
   from history only, so temporally leak-free by construction.
6. **Seasonal indices** — group×month deviation for `ilce`, `guc`, and global.
   These are how a cold meter inherits the summer ramp it has never lived through.
7. **Derived** — `lvl_est` (best available level with hierarchy fallback),
   `naive_log` (= level + seasonal deviation, the baseline), `m_vs_group`,
   `is_cold`, `log_guc`.

## Status as of 2026-08-28 (historical)

> A snapshot kept for its reasoning, which still holds. It predates uploads
> #6–#11. The final result is in `docs/LEDGER.md`: private RMSLE **1.03576**
> (91st of 493), from upload #11.

**Leaderboard ledger** — five submissions, the only calibration that exists.
Local folds are advisory; these are measured. Recorded from now on in
`docs/LEDGER.md`, which is tracked (the rest of `docs/` is not, which is how
this table drifted in the first place).

| # | recipe | features | LB RMSLE |
|---|---|---|---|
| 1 | `num_leaves=63`, 1200 rounds, no blend, `noagri` | 145 | 1.06963 |
| 2 | `num_leaves=31`, 800 rounds, **blend α=0.7** | 152 | 1.09317 |
| 3 | `num_leaves=31`, **2000 rounds**, no blend, `noagri` | 152 | 1.06782 |
| 4 | as #3 + the **full** agronomic block | ~179 | 1.06807 |
| 5 | as #3 + `agrilite` + nested prior + `COLD_PRIOR=0.0` | 152 | **1.05316** |

Rows 3–5 were reconstructed on 2026-08-28 from four mutually inconsistent
statements across these docs; the #3/#4 split still needs one confirmation from
the Kaggle submissions page. The fix was a tracked `docs/LEDGER.md`; its
header explains why.

Shipped configuration is #5: LightGBM at `num_leaves=31, min_data_in_leaf=100,
lr=0.02, feature_fraction=0.7`, 2000 rounds, **no naive blend**, clipped at 0,
`FEATURES="agrilite"`, `COLD_PRIOR=0.0`, `COLD_SEAS=1.0`.

### What the ledger established

**The naive blend was a CV artifact — this is the important one.**
`naive_log = lvl_est + seas_dev`, and `seas_dev` prefers `m_month_dev`, the
meter's own deviation for the target calendar month. That column only exists
if the target month already occurred in the meter's history:

| fold | target months in history | own-month coverage | verdict on α=0.7 |
|---|---|---|---|
| `aug_sep_2025` | none | 0.0% | helps −0.031 |
| `sep_dec_2025` | none | 0.0% | helps −0.066 |
| `dec_mar_2026` | Jan/Feb/Mar | 35.7% | **hurts +0.006** |
| **real test** | Apr/May/Jun/Jul | **36.4%** | **hurts +0.0235** |

The two folds that voted for the blend have a naive with *no seasonal opinion
at all* — it degenerates to a level estimate, so mixing it in is pure
shrinkage-toward-the-mean and looks helpful. The one fold structurally matched
to the real test voted against, and the leaderboard agreed with it. **Weight a
fold by whether its naive has the same own-month coverage as the test**, not
by equal vote.

**Leaves and rounds are one knob, not two.** Effective capacity ≈
`num_leaves × rounds`: #1 = 75,600, #2 = 24,800 (0.33×), #3 = 62,000. Cutting
both at once is what made #2 collapse; restoring the product recovered it.

**#3 beats #1 by 0.00181, which is inside the noise.** Treating per-row errors
as independent makes that 4σ, but errors cluster hard by meter (≈122 rows
each); at an intra-meter error correlation of 0.3–0.6 it is 0.5–1.7σ. So #1
and #3 are indistinguishable on the public board. What *is* firmly established
is that #2 was worse — that gap is ≈18σ even under clustering.

### Fold RMSLE (model / naive), at the shipped capacity

| fold | model | naive |
|---|---|---|
| dec_mar_2026 (primary) | 0.9936 | 1.1960 |
| sep_dec_2025 (transition) | see `models/cv_results_*.json` | 1.2779 |
| aug_sep_2025 (summer) | — | 0.9640 |

Numbers quoted in `docs/EXTERNAL-DATA.md` §6 come from `capacity_sweep.py`,
which builds its own training frames; they are not interchangeable with
`train.py --fold` output. Compare within one harness only.

### Where the remaining error is — and what was done about it (2026-08-27)

Cold-start meters score RMSLE **1.93** against 0.99 overall on `dec_mar_2026`,
at 22% of test rows. Decomposed against the leaderboard, **63–72% of the
squared error is cold start** under either transfer assumption. Re-based on the
post-routing score (1.05316) with post-routing fold numbers it is **60–70%** —
routing moved the score without moving the balance.

The diagnosis turned out to be sharper than "the features are weak": on every
fold the boosted model is **worse on cold rows than `lvl_est`, one of its own
input columns** (1.899 vs 1.717, 1.933 vs 1.849, 2.213 vs 1.928). Cold rows are
11% of training and 22% of test, so splits are chosen to fit warm rows and a
cold row — every `m_*` NaN — lands wherever the NaN default direction sends it.

Two changes, both shipped:

1. `features.NEST_LAYERS` — parent-anchored empirical-Bayes shrinkage replaces
   shrinking every group toward the global mean. Out-of-sample cold R²
   0.040 → 0.151. This also corrects a headline EDA claim: the R²=0.594 for
   `tanim[:6]`+`guc` was in-sample on warm meters and does **not** transfer —
   out-of-sample on cold meters the prefix hierarchy is the *weakest* of the
   available groupings (0.031) and plain `guc` is the strongest (0.138).
2. `train.py --cold-prior 0.0` — rows with no history are predicted by that
   prior rather than the model. Pure post-processing, so the round count and
   feature set stay as calibrated. Wins all three folds; fold sum
   3.0491 → 2.9163.

`--cold-seas` must stay at 1.0: the folds prefer a flat cold prediction, but at
four of eight cutoffs `seas_dev` is identically zero on cold rows and at the
rest the window is winter. At the real cutoff the group index implies a Jul−May
ramp of +0.625 log units against +0.647 in the 2025 actuals — it is calibrated,
and flattening it would under-predict 60,495 cold July rows by ~0.36 log units.
This is the same own-month-coverage trap that made the α=0.7 blend look good.

**Read no fold difference below the measured noise floor as real** — and the
floor differs by row population. Re-running an identical configuration with a
different feature-column order moves cold RMSLE by 0.045 and overall by 0.003.
Re-running the primary fold at three seeds gives warm 0.7502 / 0.7383 / 0.7389:
**sd ≈ 0.007 on warm**, with `best_iteration` swinging 237 / 308 / 272. The
"~0.02 on warm" figure previously quoted here was carried over from the cold
measurement and overstates it by ~3×; 0.003 understates it.

## Priorities as of 2026-08-28 (historical)

Executed: capacity sweep (31/100), rounds measurement (800 via curve +
scaling), naive ensemble (α=0.7), sibling cold-start features, cooling-beta
shrinkage. Rejected with evidence: residual boosting from the naive
(`--base-margin`), `days_since_activation`, zero-forcing.

Remaining at the time, in order (what became of each is in
`docs/LEDGER.md`): calibration uploads
(naive + v2), dedicated cold-only model, summer sample weighting, April
training coverage via a thin-history cutoff, CatBoost diversification.
