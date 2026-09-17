# EDA Findings — GDZ Elektrik Datathon

All numbers below were computed from `data/raw/`. Reproduce with
`src/data.py` + the snippets in `notebooks/`.

## 1. Shape of the task

| | |
|---|---|
| Task | Daily electricity consumption (`tuketim`) per meter (`tanim`) |
| Train | 1,226,237 rows · 5,344 meters · **2025-01-01 → 2026-03-31** (455 days) |
| Test | 714,688 rows · 7,036 meters · **2026-04-01 → 2026-07-31** (122 days) |
| Submission id | `<tanim>_<YYYY-MM-DD>` |
| Missing values | **None**, in either file |

This is a **pure forecasting task with a 122-day blind horizon**. No actuals
arrive during the test window, so at prediction time every meter-level signal
must be frozen at 2026-03-31. Short lags (`lag1`, `lag7`) are unusable — a
trap worth stating explicitly, because they are the first thing one reaches for
and they score brilliantly in a careless backtest.

## 2. The target is extreme-tailed — this drives everything

```
mean   3,251.9      p50     1,075.20     p99     14,653.80
min        0.0      p75     2,748.48     p99.9  163,654.20
max 50,403,051.0    p95     6,851.60     zeros   57,536 (4.69%)
```

Five orders of magnitude, **no negatives**, 4.7% exact zeros. The extremes are
*not* data errors — they are consistently large meters (one `guc=35800`
meter in İZMİR>METROPOL>KONAK sustains ~40M every day). Do not clip them
away.

**Consequence, and the single most useful finding in this EDA:** per-meter
month-to-month correlation is far stronger in log space than raw.

| | raw | log1p |
|---|---|---|
| corr(Feb level, Mar level) | 0.745 | **0.980** |
| corr(Mar level, Jul level) | 0.297 | **0.859** |

Model in `log1p` space. In raw space the objective is dominated by a handful of
giant meters and the other 99% of rows contribute almost nothing.

## 3. ~29% of test meters have never been seen — the main scoring battleground

| | meters | rows |
|---|---|---|
| In train **and** test (warm) | 5,012 | 556,319 (77.8%) |
| **Test only (cold start)** | **2,024 (28.8%)** | **158,369 (22.2%)** |
| Train only (churned) | 332 | — |

Every cold meter's test window *ends* 2026-07-31 but *starts* somewhere in
May–June 2026 — they are commissioned mid-window. 1,278 of them start on
exactly 2026-05-11 (a batch commissioning).

The meter fleet is growing steadily (64k rows in Jan 2025 → 121k in Mar 2026),
so cold start is structural, not an artefact.

### `tanim` encodes a substation hierarchy — but see the correction below

`tanim` prefixes are highly informative about a meter's level. R² on per-meter
log-level (meters with ≥30 obs, n=4,521):

| features | R² |
|---|---|
| `guc` alone | 0.228 |
| `lokasyon` alone | 0.120 |
| `guc` + `lokasyon` | 0.321 |
| **`tanim[:6]` + `guc`** | **0.594** |
| `tanim[:5]` + `guc` | 0.395 |

Coverage for cold meters: 99.9% share a 3-prefix with a train meter, 97.0% a
5-prefix, **93.3% a 6-prefix**. So the prefix is both strong *and* available.
This is confirmed downstream — `tanim_p6` lands 4th by gain in the fitted model.

#### CORRECTION (2026-08-27): that R² does not transfer to cold meters

The table above is **in-sample, on warm meters with ≥30 observations**. It says
how well a prefix separates meters whose levels you already know. It does *not*
say how well it predicts a meter you have never seen — which is the only thing
cold start needs.

Measured properly — fit the group means on history only, score them on the
*genuinely* cold meters of the next 122 days, at five cutoffs (2025-08-31 …
2025-12-31), row-weighted R² on each meter's own future mean log level:

| estimator (fitted on history, scored out-of-sample) | R² |
|---|---|
| **`guc` alone, smoothed** | **0.138** |
| `ilce` + `guc` | 0.090 |
| `tanim_p6` + `guc` (what `lvl_est` actually used) | 0.031 |
| `tanim_p6` alone | 0.028 |
| `tanim_p7` | −0.001 |
| `tanim_p6`, unsmoothed | −0.154 |

The prefix hierarchy is **the weakest** of these out-of-sample, not the
strongest, and unsmoothed it is worse than predicting the global mean. Two
reasons: `tanim_p6` groups hold a median of **3** meters, and conditioning on
p6 *destroys* the `guc` signal rather than refining it, because the k=10
smoothing then pulls the tiny group ~77% of the way back to the **global**
mean — not back to its `guc` cell.

Prefix depth does not rescue it: p7 has 2,083 groups at median size 1, so its
in-sample R²=0.591 is pure memorisation and its cold coverage falls to 70%.

**Fix (implemented, `features.NEST_LAYERS`):** shrink each level toward its
*parent's* estimate instead of the global mean —
`guc` (k=10) → `ilce×guc` (k=40) → `tanim_p6` (k=40). Out-of-sample cold R²
goes **0.040 → 0.151**, winning at all five cutoffs, on a broad enough k
plateau that the constants are not tuned. On cold rows of the primary fold that
is RMSLE **1.9332 → 1.8487**.

Two related structural notes:

- `tanim_len` is 9 for 53% of cold test meters vs a median of 8 elsewhere, but
  this is not a new convention: length is a pure function of prefix (all len-9
  IDs begin `70`), no `tanim_p6` group mixes lengths, and 1,458 train meters
  are already len-9. No action needed.
- Cold meters are commissioned mid-window: **1,326 of 2,024 start on exactly
  2026-05-11** and run 82 days. Their first observed day sits ~0.5 log units
  below their own level (a partial metering day). **Superseded by §9.3**: the
  effect is not confined to commissioning — every run boundary, first day *and*
  last day, is a partial read, which is 4,764 test rows rather than ~2,000, and
  it is now implemented as `train.py --boundary`. Commissioning-*cohort* size looks
  predictive in history (big-batch meters average 6.9 log vs 5.9) but the
  relationship does **not** survive to the cold meters it would be applied to
  (corr ≈ 0.00 to −0.08 at every cutoff) — rejected.

## 4. Seasonality: test sits on the summer ramp

Mean `tuketim` by month (train):

```
Jan 3190   Apr 2468   Jul 5459  <- peak
Feb 3151   May 2036  <- trough
Mar 2936   Jun 3573
```

**July is 2.7× May.** The test window (Apr–Jul) runs straight up the steepest
seasonal gradient in the year. A model that learns only a per-meter level and
no seasonal shape will be badly biased low by July.

Day-of-week matters much less: the *median* is nearly flat across days
(1014–1097); the mean wobbles only because large meters dominate it.

## 5. Metadata is static and clean

- `guc` and `lokasyon` are **constant per meter** — 0 meters have >1 of either,
  in train or test, and no warm meter changes either between the two files.
  They are metadata, not time-varying features. No leakage risk in using them.
- 41 distinct `guc` values (transformer ratings: 50, 100, 160, 250, 400, 630,
  1000, 1250 … 35800). Behaves like an ordered categorical.
- 47 distinct `lokasyon`, hierarchical `İL>BÖLGE>İLÇE`. Some are 2-level
  (`MANİSA>GÖRDES`), some 3-level (`İZMİR>METROPOL>KONAK`) — parse defensively.
- Test introduces **no** unseen `lokasyon` and exactly **one** unseen `guc`
  (30930). Categorical encoders are safe.

## 6. Series are ragged — do not assume a rectangular panel

- Median series length is **170 days**, not 455. Only 1,253 of 5,344 meters
  have the full history.
- 1,240 meters have internal gaps (up to 446 days missing).
- 1,415 meters stop before 2026-03-31 (churn); 3,285 start after 2025-01-01.
- 298 meters are **all zero** across their entire history; 354 are >50% zero.
- For warm meters the train→test gap is 1 day for 3,921 of them, but 493 have a
  45-day gap and ~600 have gaps of 240–490 days. Feature code must handle
  staleness (`m_stale_days` exists for this).

## 7. The metric is RMSLE — confirmed

From `docs/evaluation.md`:

> RMSLE = sqrt( mean( (log(1+tahmin) − log(1+gerçek))² ) ) · lower is better ·
> negative predictions are treated as 0.

The organisers chose it explicitly so that "a 2× error on a 100 kWh transformer
and a 2× error on a 1M kWh transformer draw the same penalty". That is the
single most important fact for modeling, and it lines up exactly with §2:
**train with an L2 objective on `log1p(tuketim)` and RMSLE is optimised
directly.** No metric-specific post-processing is needed beyond clipping
predictions at 0.

It also means raw-scale error is a distraction. On the primary fold the fitted
model beats naive on RMSLE (1.037 vs 1.197) while *losing* on MAE (1891 vs
1785) and SMAPE (51.2 vs 45.4) — under RMSLE that trade is correct and should
be taken. Ignore the raw-scale columns when selecting models.

## 8. Beyond the leaderboard

`docs/evaluation.md` also states that the **top 20 on the private leaderboard
share their notebooks** with Coderspace and GDZ/ADM Elektrik, and ~10 teams are
invited to present to a jury. Scoring is therefore *technical evaluation +
jury evaluation*, not leaderboard alone. Keep the notebook readable and the
reasoning explicit — that is part of the score, not overhead.

(The detailed technical/jury criteria are referenced in `docs/evaluation.md`
but the text is truncated — worth pasting the rest in.)

## 9. Data handling: what the frames encode (2026-08-28)

Answers to the questions §1–§6 left open. Everything here is measured on
`data/raw/`; the reproduction scripts are inline in the jury notebook §2.

### 9.1 Metadata is static — confirmed harder than §5 claimed

- **`guc` never varies within a meter over time.** 0 of 5,344 train meters have
  more than one value; 0 across train ∪ test. So a `guc` change is never a
  physical re-rating event mid-history, and the cold prior's strongest grouping
  (`NEST_LAYERS` starts at `guc`) is never computed across a discontinuity.
- Same for `lokasyon`: 0 meters change district, in either file or between them.
- **No duplicate `(tanim, tarih)` rows** in train or test.
- All 47 districts in train ∪ test resolve in `geo.py`. Nothing reaches
  `PROVINCE_FALLBACK`.

### 9.2 The test frame encodes each meter's active window — and we now use it

`test.csv` is 83.3% dense (714,688 of 7,036 × 122). 93.5% of meters have one
contiguous window; 3,108 start after 2026-04-01 (2,222 of them on 2026-05-11,
of which 1,326 are cold meters); 241 stop before 2026-07-31.

Which `(tanim, tarih)` pairs exist is an **input**, not a label — it is the row
set we are asked to predict. It is therefore outside the cutoff rule, which
governs *target-derived* features. `check_leakage.py` §6 asserts the
distinction mechanically rather than leaving it as an argument: corrupt every
post-cutoff `tuketim` and the derived shift vector comes out bit-identical.

**The 241 early stoppers are a genuinely different population**: 13,451 rows
(1.88% of test), median window 58 days against 122. The 179 warm ones sit at
mean log level **5.446 against 6.390** for full-window warm meters, and their
trailing-28-day trend is **−0.097 against −0.045** — smaller meters, declining
faster.

But we are *not* over-predicting them into a dead window. There is no run-down:
against their own plateau, churned meters in train sit at +0.127 over days
14–29 before the end, +0.068 over days 7–13, and +0.023 over the last 1–6 days.
The level holds and then the rows simply stop existing. Only the **final row**
is wrong, and that is §9.3.

### 9.3 The first and last day of every run is a partial read

This supersedes the "commissioning day" note in §3, which caught the first-ever
day only (~1.3% of cold rows) and valued it at ~0.003.

Measured against each meter's own interior rows:

| | n | mean dev (log1p) | raw ratio to interior |
|---|---|---|---|
| run START only | 4,868 | **−0.622** | 0.545 |
| run END only | 3,008 | **−0.993** | 0.339 |
| single-day run | 462 | **−1.813** | — |
| interior rows | 1,211,022 | −0.000 | 1.000 |
| run start at 2025-01-01 (censored) | 2,059 | −0.072 | — |
| run end at 2026-03-31 (censored) | 3,910 | −0.055 | — |

The last two rows are the control. Where a run ends because the *file* stops
rather than because the meter stops, there is no step — so this is a metering
artefact, not an artefact of how the plateau was defined. A start read is
roughly half a day (0.545), an end read roughly a third.

It is not only commissioning: resuming after an internal gap shows the same
step (−0.691, n=2,187) at every gap length from 2 days to 400.

In the test frame, 4,764 rows (0.667%) are uncensored boundaries — 3,778
starts, 904 ends, 82 single-day runs. Implemented as `train.py --boundary`;
worth ≈ −0.0017 RMSLE.

### 9.4 Absence is not a suppressed zero, and `m_*` means are not biased

Train is 50.4% dense (1,226,237 of 5,344 × 455). The 1,205,283 absent cells
decompose as:

| | cells | share |
|---|---|---|
| before the meter's first read (not yet commissioned) | 958,108 | 79.5% |
| after the last read (churn) | 177,359 | 14.7% |
| internal gaps | 69,816 | 5.8% |

**Absence does not encode zero.** Three independent checks:

1. Zeros are recorded explicitly and abundantly — 57,536 rows (4.69%), 1,907
   distinct zero-runs, **601 of them ≥7 days**, longest 455 days, and 298
   meters are zero for their entire history. A pipeline that dropped zeros
   could not produce those.
2. If gaps were suppressed zeros, meters with gaps would show *fewer* explicit
   zeros. They show **more**: 15.4% of gap meters have at least one explicit
   zero against 8.8% of gap-free meters.
3. The reads on either side of a gap are partial (§9.3), which is the signature
   of a meter that stopped and restarted — not of a value that was deleted.

**Consequence for the feature set: there is no upward bias in `m_lt_mean`.**
The estimand is "level on a day this meter is present", and `test.csv` has the
same structure — an absent day is never scored. A mean over present rows is
therefore the correct estimator, and it is correct for intermittent meters too.

The one residual is the opposite sign and tiny: the ~8,300 boundary rows of
§9.3 *are* included in the per-meter aggregates, biasing them very slightly
**low** — under 0.05 log units for a meter with 30 observations, negligible
above 100.

### 9.5 The churned fleet was poisoning the cold prior

At the real cutoff, **740 of 5,344 history meters (13.8%) had not reported for
over 91 days**, and their mean log level is **5.641 against 6.406** for the
active fleet. The nested prior was fitted over all of them, so it
under-estimated a brand-new meter by +0.319 log units on average. Fixed in
`features.PRIOR_ACTIVE_DAYS`; the measurement is in `docs/LEDGER.md` (#6).

## 10. Data handling, round two (2026-08-29)

Answers to the five data questions §9 left open. Same protocol as §9: measured
on `data/raw/`, model-free where possible, at the five cutoffs
2025-08-31 .. 2025-12-31 unless stated. The harness reproduces the real fold's
cold-row numbers exactly at the 2025-11-30 cutoff (1.8690 with the all-history
prior, 1.8426 with the active-fleet prior), so its absolute levels are
comparable with the fold reports.

### 10.1 Staleness is continuous, `is_cold` is binary -- and that is correct

The worry was that we use a 400-day-stale meter's own `m_lt_mean` at full
strength while refusing a dead meter's contribution to a *group* mean
(`PRIOR_ACTIVE_DAYS`). Measured on warm rows, pooled over the five cutoffs,
comparing the meter's own mean against the nested active prior (both with the
same seasonal term):

| stale days at cutoff | rows | own mean | active prior | prior wins? |
|---|---|---|---|---|
| 0 | 1,546,270 | **0.880** | 1.639 | no |
| 1-7 | 6,995 | **1.117** | 2.087 | no |
| 8-28 | 9,618 | **1.266** | 1.493 | no |
| 29-60 | 7,351 | **1.499** | 1.623 | no |
| 61-91 | 4,131 | 2.755 | **1.354** | yes |
| 92-120 | 2,291 | 3.355 | **1.222** | yes |
| 121-181 | 2,178 | 4.597 | **1.220** | yes |
| 182-270 | 1,713 | 3.390 | **1.373** | yes |

There is an apparent crossover at ~60 days, it holds at all five cutoffs, and
**it is not about staleness.** Splitting the same rows by whether the meter's
history contains any real consumption:

| population, stale > 60d | rows | meters | own mean | active prior |
|---|---|---|---|---|
| history has consumption | 8,469 | 120 | **1.582** | 1.296 |
| history is entirely zeros | 2,004 | 26 | 7.129 | **1.325** |

91 of the 146 meters are *hurt* by routing, and the top 5 supply 64% of the
aggregate gain. The whole effect is the all-zero-history meters of §10.2. For
a stale meter with real consumption history the prior wins on only 28.8% of
meters and the median own-mean RMSLE is 0.528 against the prior's 0.885.

**Conclusion: staleness is not the routing variable, and the asymmetry with
`PRIOR_ACTIVE_DAYS` is justified rather than inconsistent.** The two uses are
different estimands. A churned meter is excluded from the *group* prior because
that prior estimates the level of a meter about to be commissioned, and such a
meter is by construction active -- the churned fleet is a biased sample for
*that* question. A stale meter's own mean estimates *its own* level, and level
is persistent: the measurement above says so directly.

On the real test frame the population the question names is 422 warm meters /
33,634 rows (4.71%) at 181+ days stale. It splits:

| | meters | rows | own history mean | we predict |
|---|---|---|---|---|
| has real consumption | 344 | 27,412 | 7.135 | 7.207 |
| all-zero history | 78 | 6,222 | 0.000 | 4.9 |

No action. Routing on a staleness threshold would move the 344 clean meters the
wrong way.

### 10.2 All-zero meters: 83% stay dead, and the ones that wake are already handled

298 train meters are zero for their entire history; 234 appear in test carrying
23,409 rows (3.28%). Outcome over the following 122 days, pooled over the five
cutoffs, by staleness at the cutoff:

| stale at cutoff | meter-cutoffs | rows | wake rate | mean truth (log) |
|---|---|---|---|---|
| 0 (still reporting zeros) | 341 | 36,393 | **5.3%** | 0.166 |
| 1-7 | 7 | 82 | 14.3% | 0.206 |
| 8-30 | 20 | 455 | 30.0% | 1.327 |
| 31-91 | 27 | 822 | 48.1% | 3.340 |
| > 91 | 40 | 1,453 | **85.0%** | 5.565 |

The outcome is **bimodal, not graded**: among the meters that wake, the median
share of non-zero days in the window is 1.000. They either stay dead or
commission fully. Wake rate at the >91 bin is stable across the five cutoffs
(0.78-1.00) and so is the level (6.6-7.3).

So the answer to "do commissioned-but-idle meters wake up inside a 122-day
window" is: **only if they have stopped reporting.** A meter still filing zeros
every day is genuinely idle and stays that way 95% of the time.

**What we already do is close to optimal, and this was only visible by checking
the shipped predictions rather than the fold deltas.** Under L2 in log space the
optimal point estimate is the mean of the outcome distribution:

| cohort | test rows | L2-optimal log | ledger #6 predicts |
|---|---|---|---|
| all-zero, still reporting | 15,695 | 0.183 | **0.196** |
| all-zero, stale > 91 | 6,661 | ~6.1 | **5.163** |

The still-reporting cohort is already at the optimum -- there is nothing to
take. (On the folds "force 0" beat the model, which is what made this look like
a lever; the *full-fit* model predicts 0.196 against a 0.183 optimum, so the
fold delta was an artefact of the fold model, not a property of the recipe.)

The stale cohort is under-predicted by ~0.9 log units, worth about **-0.004**
if corrected exactly. Routing it to the cold prior (6.85) would **overshoot**
the 6.1 optimum, and it is a fat-tailed bet: 61 of those 84 meters went dark in
the same month (2025-06) and 79 reappear in the 2026-05-11 batch, so the 13%
dead branch is one correlated event, not 84 draws. At the measured wake rate
the expected value of full routing is approximately zero and its downside is
+0.087. **Not shipped.**

### 10.3 April is 16.5% of test ROWS, not 25%

"April is 25% of the horizon" is true in days and wrong in rows:

| month | days | day share | rows | **row share** |
|---|---|---|---|---|
| 2026-04 | 30 | 24.6% | 117,604 | **16.5%** |
| 2026-05 | 31 | 25.4% | 182,673 | 25.6% |
| 2026-06 | 30 | 24.6% | 203,279 | 28.4% |
| 2026-07 | 31 | 25.4% | 211,132 | **29.5%** |

So many meters commission mid-window that July carries 1.8x April's rows. Any
statement weighted by horizon days over-weights April by half and under-weights
July by a sixth. This matters for `--min-hist 89`, and not in the way the
row share alone suggests: `analysis/q6_minhist.py` measures it.

### 10.4 The run-boundary constants are already the full-history estimates

`train.BOUNDARY_SHIFT` is three hardcoded numbers. Re-derived from the history
available at each cutoff:

| cutoff | start | end | solo |
|---|---|---|---|
| 2025-08-31 | -0.647 | -0.941 | -1.938 |
| 2025-09-30 | -0.566 | -1.044 | -1.952 |
| 2025-10-31 | -0.553 | -1.051 | -1.881 |
| 2025-11-30 | -0.544 | -1.049 | -1.831 |
| 2025-12-31 | -0.593 | -1.051 | -1.843 |
| **2026-03-31 (real)** | **-0.623** | **-0.994** | **-1.810** |
| *shipped constants* | *-0.622* | *-0.993* | *-1.813* |

Every shipped value sits inside the 95% CI of its full-history estimate
(start [-0.655, -0.591], end [-1.038, -0.950], solo [-1.988, -1.632]) and the
re-derivation moves the test frame by **0.00000**. They drift by up to 0.08 at
earlier cutoffs, so deriving them would be the more honest construction, but at
this cutoff it is a no-op. Note also that the medians are far smaller than the
means (start -0.500 vs -0.623); under L2 in log space the mean is the correct
estimator, which is what is shipped.

### 10.5 A new meter reaches its settled level on day 1 (2026-08-30)

§9.3 established that a run's first day is a partial read. The obvious next
question is whether the *following weeks* are also low — a newly commissioned
transformer picking up customers would ramp toward its eventual level, and that
would be a shape the flat cold prior cannot carry. It would matter a lot: the
2026-05-11 batch commissions 41 days into the horizon and is 68% of all cold
test rows.

Measured on 1,747 meters commissioned after 2025-02-15 with ≥30 settled days,
each row expressed as its deviation from *its own* settled level (days 61–150)
after subtracting **the same district's established meters on the same date** —
the control that kills the seasonal confound, since a meter commissioned in
April otherwise fakes a ramp simply by moving into summer:

| days since commissioning | mean | se |
|---|---|---|
| 0 | **−0.656** | 0.030 |
| 1–3 | −0.0387 | 0.0138 |
| 4–7 | −0.0206 | 0.0104 |
| 8–14 | −0.0080 | 0.0073 |
| 15–21 | −0.0082 | 0.0073 |
| 22–30 | −0.0011 | 0.0061 |
| 31–45 | −0.0042 | 0.0044 |
| 46–60 | +0.0129 | 0.0037 |
| 61–90 | +0.0196 | 0.0018 |

**Day 0 is the §9.3 partial read and nothing else is there.** The −0.656
reproduces §9.3's −0.622 run-start estimate from an independent construction,
which is a useful cross-check on `BOUNDARY_SHIFT`. From day 1 the meter is
already at its settled level; nothing past day 7 exceeds 0.02 log units and the
sign flips.

Split by commissioning batch, the last version of the hypothesis dies too:

| batch | d1–30 | d31–60 |
|---|---|---|
| solo/small (<10) | −0.0415 | −0.0347 |
| 10–49 | −0.0016 | +0.0170 |
| **big batch (≥50)** | **+0.0004** | **+0.0168** |

Only meters commissioned *alone* ramp at all, and the 2026-05-11 batch is a big
batch. Consistent with §10.2 and with the batch-membership rejection in
`src/features.py` (`PRIOR_ACTIVE_EXTRA_LAYERS`): **a commissioning batch shares a date, not a level and not a
trajectory.**
