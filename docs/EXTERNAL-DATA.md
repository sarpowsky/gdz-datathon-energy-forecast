# External data

External data is permitted for this datathon provided it is declared in the
notebook's credits section. This file is the source of truth for that
declaration — copy §1 into the notebook verbatim.

The shipped notebooks are written in **Turkish** (the jury is GDZ/ADM staff), so
§1 below is the Turkish text that appears in
`notebooks/submission/01-gdz-forecast.ipynb` §9. The rest of this document stays
in English, matching `src/` and the other `docs/` files.

---

## 1. Credits — paste this into the notebook

> ## 9. Kaynakça — kullanılan dış veri kaynakları
>
> Bu çözümde dış veri kullanılmıştır ve yarışma kurallarının gerektirdiği üzere
> burada beyan edilmektedir.
>
> **Open-Meteo Historical Weather API** — <https://open-meteo.com/>
> Veri kümesindeki 47 İzmir ve Manisa ilçesi için günlük hava durumu
> (2024-11-01 → 2026-07-31, ayrıca 2015–2024 iklim normali temeli). Altyapı
> verisi: **ERA5 / ERA5-Land yeniden analizi**, üretici **Copernicus İklim
> Değişikliği Servisi (C3S), ECMWF**. Lisans **CC BY 4.0**. Ücretsiz, API
> anahtarı gerektirmez. `src/weather.py` ile çekildi.
>
> Aynı kaynaktan çekilen **tarımsal değişkenler**: kök bölgesi toprak nemi
> (0–100 cm ortalama), **FAO-56 referans buharlaşma-terlemesi (ET0)**, buhar
> basıncı açığı ve güneşlenme süresi — yine 47 ilçe için günlük, 2024-11-01 →
> 2026-07-31, 2015–2024 normali ile birlikte. Bunlar sulama pompalarının
> yükünü açıklamak için eklendi; gerekçe aşağıda §2b'de ölçümüyle birlikte
> verilmiştir.
>
> **Türkiye resmî tatil takvimi** — 2025–2026 için resmî tatiller, arefe yarım
> günleri ve kamuda ilan edilen idari izin köprüleri; Resmî Gazete /
> Cumhurbaşkanlığı Kabine duyurularından, Hürriyet, NTV, İş Bankası ve CottGroup
> tatil takvimlerinde raporlandığı biçimde derlendi. `src/calendar_tr.py` içinde
> kodlandı.
>
> `src/geo.py` içindeki ilçe koordinatları, makineyle geokodlanmış değil elle
> derlenmiş ilçe merkezleridir (WGS84).
>
> Başka hiçbir dış kaynak kullanılmadı. Kazımayı yasaklayan hiçbir siteden veri
> çekilmedi ve ücretli ya da lisans kısıtlı hiçbir veri kümesi kullanılmadı.

For an English reader: Open-Meteo Historical Weather API (ERA5 / ERA5-Land
reanalysis by the Copernicus Climate Change Service at ECMWF, CC BY 4.0, no API
key) for daily weather across the 47 districts, plus a hand-compiled Turkish
statutory-holiday and administrative-leave calendar. No other external source is
used. Nothing is scraped from a site that prohibits it, and no paid or
licence-restricted dataset is involved.

---

## 2. Why weather, specifically

`docs/EDA-FINDINGS.md` §4 is the whole argument:

> July is 2.7× May, and the test window (Apr–Jul) runs straight up the
> steepest seasonal gradient in the year.

Without an exogenous driver the model must *extrapolate* that ramp from
`doy_sin/doy_cos` and a per-meter month profile. Temperature is the physical
cause of the ramp, and — this is the part that matters — it is **observable for
every date in the horizon**, because the horizon (2026-04-01 → 2026-07-31) is
in the past and ERA5 covers it.

Measured at İzmir/Konak, the driver the model was previously guessing:

| month | mean CDD22 |
|---|---|
| Apr 2026 | 0.00 |
| May 2026 | 0.50 |
| Jun 2026 | 5.46 |
| Jul 2026 | 7.21 |

A 14× swing in cooling demand across the horizon, now supplied as a covariate
rather than inferred.

## 2b. The ramp is irrigation, not air conditioning

Section 2 assumed the Apr–Jul ramp is a cooling load. Measured on the training
data, it mostly is not.

Regressing each district's mean daily `log1p(tuketim)` on cooling degree-days
and on 14-day trailing rainfall over May–Sep 2025, then correlating those two
response coefficients against the district's own Jul/Apr ramp:

| district response | correlation with the Jul/Apr ramp |
|---|---|
| cooling degree-days (`w_cdd22`) | **+0.15** |
| 14-day trailing rain | **−0.45** |

87% of districts consume *more* when it has not rained recently. And the
ordering is not subtle:

| hardest-ramping | ramp | rain response | flattest | ramp | rain response |
|---|---|---|---|---|---|
| BEYDAĞ | 4.87× | −0.23 | GÜZELBAHÇE | 0.78× | −0.04 |
| KINIK | 4.49× | −0.29 | DEMİRCİ | 0.90× | −0.07 |
| ALAŞEHİR | 3.45× | −0.24 | BALÇOVA | 1.07× | −0.01 |
| SARUHANLI | 2.77× | −0.37 | NARLIDERE | 1.29× | +0.18 |
| KİRAZ | 2.79× | −0.25 | KULA | 1.39× | −0.12 |

The hard rampers are the Küçük Menderes and Gediz irrigation basins. The flat
ones are coastal-urban İzmir — which is where an air-conditioning story would
predict the *largest* ramp, not the smallest. ÖDEMİŞ, the single largest
district in the file by row count (73,962 rows, 399 meters), sits in the
irrigated Küçük Menderes plain.

So the exogenous driver the model needed was root-zone water, and `w_cdd22`
was a proxy that happens to be correlated with the season. `AGRI_VARS` in
`src/weather.py` supplies the real one.

### What that means for 2026

Apr–Jul 2026 was not only cooler than 2025, it was substantially **wetter** —
and the water anomaly is the larger of the two:

| Apr–Jul, district mean | 2025 | 2026 |
|---|---|---|
| temperature anomaly vs 2015–24 | +0.53 °C | **−0.77 °C** |
| CDD22 | 3.36 | 2.30 |
| root-zone soil-moisture anomaly | −0.051 | **+0.020** |
| 30-day water deficit vs normal | +16.5 mm | **−9.7 mm** |
| mean consecutive dry days | 17.8 | **7.6** |

`season_check.py` now carries a dryness term alongside the cooling term. What
it shows, measured on the shipped submission, is more specific than expected:

| month | gap, heat-only adjustment | gap, heat + dryness |
|---|---|---|
| Apr | −0.090 | **−0.058** |
| May | −0.066 | **−0.030** |
| Jun | −0.152 | **−0.113** |
| Jul | −0.191 | **−0.147** |

The wet summer explains 0.013–0.032 log units of each month's *level* gap —
roughly a quarter of it. But it does **not** explain the *ramp*: May 2026 was
further above its normal soil moisture than July was, so adding the dryness
term moves the Jul−May shortfall the wrong way, from −0.115 to **−0.117**.

That is a negative result worth stating plainly. The irrigation mechanism is
real and it improves both the model and the diagnostic, but the residual
under-ramp survives it and remains the largest known open bias.

#### Independent corroboration of the irrigation reading (2026-08-27)

The mechanism claim rested entirely on our own district-level correlation, which
is confounded — irrigated districts also differ in meter mix, `guc` and meter
size. Two outside sources, found by search and recorded here as declared
external evidence (they inform interpretation only; no column is derived from
them):

- **DSİ** reports that in the Küçük Menderes basin the **2026 summer irrigation
  season runs to 72 days, up from 29**, across 205,100 dekar newly under
  modern (pressurised) systems. Pressurised irrigation is pumped, so it draws
  *more* electricity per hectare than the gravity systems it replaces. This is
  inside our horizon and in the exact basin the district regression flagged as
  steepest.
- **Gediz-Mesir-Sarıkız Sulama Birliği** bills its irrigation tariff over
  **May–June**, with a surcharge from July — an independent statement of when
  the pumping season runs, matching the Jun→Jul ramp in the data.

This does not remove the confound (a within-district or meter-level control
would), but it does mean the mechanism is no longer supported only by our own
correlation. State it in the notebook at that strength — corroborated, not
proven.

#### Cross-check of `season_check.py`'s adjustment coefficients

`season_check.py` scales its 2026 expectation by the **mean per-meter** fitted
beta. That is a fragile construction, so it was checked against a completely
different estimator: a two-way (district, month) fixed-effects regression of
mean log consumption on district-month mean weather, over 705 cells and 1,927
meters with ≥300 observations.

| coefficient | `season_check` (mean per-meter beta) | TWFE panel |
|---|---|---|
| cooling, `w_cdd22` | **+0.0523** | **+0.0371 ± 0.0128** |
| dryness, `w_smd` | +0.0089 | +0.0049 ± 0.0063 |

Two things follow, and they point the same way:

1. The cooling coefficient in use is ~40% larger than the independent estimate
   (though only ~1.2 SE above it). The panel estimate is much closer to the
   *median* per-meter beta (+0.0399) than the mean (+0.0523) — the mean is
   pulled by a right tail (sd 0.120, p90 +0.155). Meters that get a fitted beta
   at all are also larger than those that do not (mean log level 6.39 vs 6.20),
   so the covered subset is not representative.
2. The dryness coefficient is **statistically indistinguishable from zero** at
   the aggregate level, which is why adding it barely moved the diagnosis.

The direction matters. `adj = b · Δcdd` with Δcdd negative (2026 cooler), so an
**inflated** `b` pushes the 2026 expectation *down* and makes the model look
*better* than it is. Substituting the panel coefficient would make the measured
under-ramp **larger**, not smaller. So the answer to "is the expectation too
generous, and is the under-ramp an artefact?" is: no — if anything the current
check understates the shortfall. The under-ramp is not explained away by a
faulty expectation.

This does **not** license a monthly calibration on top of the model. It says the
bias is probably real; it does not say the expectation is accurate enough to
calibrate *against*, and a one-parameter July correction fitted to a diagnostic
this soft could easily cost more than it buys. Left open deliberately.

### The honesty caveat

A production forecast made at 2026-03-31 would have had *forecast* weather, not
observed weather. This model uses observed. That is legitimate under the
competition rules (publicly available data, declared) but it is not what a
deployed GDZ system would have, and the notebook says so rather than leaving
the jury to notice. The calendar features carry no such caveat — holiday dates
are known years ahead.

---

## 3. What was built

| file | contents |
|---|---|
| `src/geo.py` | 47 district → (lat, lon), hand-compiled and bbox-validated |
| `src/weather.py` | Open-Meteo fetch, cache, and the derived `w_*` panel |
| `src/calendar_tr.py` | Turkish working calendar, the `c_*` panel |
| `src/check_leakage.py` | mechanical leakage tests (§5) |

**65 external feature columns**, in three groups:

- **`w_*` (32)** — temperature, apparent temperature, humidity, precipitation,
  solar radiation, wind, daylight; cooling/heating degree-days at two bases;
  3/7/14/30-day rolling means (buildings integrate heat over days, not hours);
  consecutive hot/cold day runs; and anomalies against a 2015–2024 climatology.
- **`c_*` (11)** — statutory holidays, arefe half-days, administrative-leave
  bridges, contiguous non-working block length and position, signed distance to
  the nearest bayram, school summer break.
- **response terms** — per-meter and per-group sensitivity of log consumption
  to degree-days, and the resulting expected uplift (§4).

### The 9-day block inside the horizon

Kurban Bayramı 2026 is 27–30 May, but Monday 25 May (full) and Tuesday 26 May
(arefe, half) were announced as public-sector administrative leave. With the
flanking weekends that is **23–31 May 2026: nine consecutive non-working days,
inside the horizon**. Industrial districts in Manisa shut for a block like
that. A boolean `is_holiday` on four dates cannot express it, which is why
`calendar_tr.py` derives `c_run_len_ext` (= 9 across that span) rather than a
flag.

---

## 4. Reproducing

```bash
.venv/bin/python src/data.py        # rebuild parquet cache (REQUIRED, see §7)
.venv/bin/python src/weather.py     # loads the shipped panel; --force re-downloads (~7 min)
.venv/bin/python src/calendar_tr.py # prints the Kurban 2026 block for review
.venv/bin/python src/check_leakage.py
```

The panel ships in `data/external/` (CC BY 4.0, see its README), so a fresh
clone needs no download. `weather.py --force` rebuilds it into `data/interim/`,
which `weather.load()` then prefers; the shipped copy is never overwritten.

`weather.py` checkpoints every chunk to `data/interim/_wx_parts/`, so a
rate-limit failure costs only the remaining chunks — just rerun it. Open-Meteo
meters by call *weight* (locations × days × variables), so the fetch is
deliberately slow: 3 districts per request, 5 s apart.

---

## 5. Leakage

This is the project's central risk (`docs/MODELING-PLAN.md`, "The one rule
that governs correctness"), and adding external
data widens the surface. The features split into two classes with different
guarantees.

**Exogenous — `w_*` and `c_*`.** Pure functions of (district, date). They never
touch `tuketim`, so they can be joined directly onto horizon rows at any
cutoff, exactly like `month` or `is_weekend`.

A note on the "no short lags" rule: that rule bans lags *of the target*,
because no actuals arrive during the horizon. `w_tmean_7d` is a different
object — the ERA5 archive covers every horizon date, so a 7-day trailing mean
temperature on 2026-07-15 is genuinely available at scoring time. Weather lags
are legal; target lags are not.

**Target-derived — `m_*_beta`, `g_*_beta`, `*_uplift`, `naive_log_wx`.** These
regress log consumption on degree-days, so they *are* built from the target and
are subject to the full rule: computed only from `hist` (rows ≤ cutoff), and
reaching training rows exclusively through `samples.build_training_frame`'s
rolling origins.

### How it is tested

`src/check_leakage.py`, 11 assertions. The load-bearing one:

> **future-blindness** — replace every post-cutoff `tuketim` with uniform random
> noise in [0, 10⁷], rebuild the design matrix, and require it to come out
> bit-identical. Passes: **137 numeric features across 444,076 rows, unchanged.**

Also asserted: `w_*`/`c_*` are invariant to how much history is supplied (while
`m_*` do respond, so they are not inert); `features.build()` raises if handed a
`hist` reaching past the cutoff or a `frame` starting at or before it; every
row emitted by the rolling-origin builder post-dates its own cutoff; and the
weather panel has no district or date gaps.

---

## 6. Measured impact

A/B on identical folds and parameters, `--features base` (external columns
dropped) vs `--features all`. RMSLE, lower is better.

**With the original over-capacity parameters** (`num_leaves=255`, `lr=0.05`):

| fold | base | all | Δ |
|---|---|---|---|
| `dec_mar_2026` (winter) | **1.0094** | 1.0385 | +0.029 *worse* |
| `aug_sep_2025` (summer) | 0.8566 | **0.7712** | −0.085 |

**With tuned capacity** (`num_leaves=63`, `lr=0.02`, `min_data_in_leaf=300`,
`feature_fraction=0.7`, the change queued at the time):

| fold | base | all | Δ |
|---|---|---|---|
| `dec_mar_2026` (winter) | 0.9925 | **0.9847** | −0.008 |
| `aug_sep_2025` (summer) | 0.8654 | **0.7588** | **−0.107** |

**At the final swept capacity** (`num_leaves=31`, `min_data_in_leaf=100`, same
lr/feature_fraction; includes the sibling + beta-shrinkage features added
2026-08-26, so the base arm moved too):

| fold | base | all | Δ |
|---|---|---|---|
| `dec_mar_2026` (winter) | 0.9962 | **0.9862** | −0.010 |
| `sep_dec_2025` (transition) | 1.3637 | **1.3194** | −0.044 |
| `aug_sep_2025` (summer) | 0.8540 | **0.7417** | **−0.112** |

**The agronomic block, added 2026-08-27.** Four arms, one harness
(`train.py --fold`, `num_leaves=31, min_data_in_leaf=100, lr=0.02,
feature_fraction=0.7`). The `noagri` control reproduces the pre-agronomy
figures above exactly (152 features, 65 external), which is what makes the
comparison trustworthy:

| fold | base | noagri (thermal only) | all agri | **agrilite** | naive |
|---|---|---|---|---|---|
| `aug_sep_2025` (**summer**) | 0.8540 | 0.7410 | 0.7420 | **0.7266** | 0.9640 |
| `dec_mar_2026` (winter) | 0.9958 | **0.9862** | 0.9917 | 0.9904 | 1.1960 |
| `sep_dec_2025` (autumn) | 1.3640 | 1.3194 | **1.3149** | 1.3216 | 1.2779 |
| sum | 3.2137 | 3.0466 | 3.0487 | **3.0386** | — |

`agrilite` keeps the root-zone dryness columns and the per-meter response chain
(`w_sm*`, `*_dry_beta`, `dry_response`, `dry_uplift`) and drops the bulk
atmospheric-demand block (`w_et0*`, `w_vpd*`, `w_sun`, `w_wdef*`, `w_dry_run`).
Shipping the *whole* block is worse than shipping none of it: 27 extra columns
at `feature_fraction=0.7` dilute the per-tree sample more than they inform.

**The result is a genuine split, not a clean win.** `agrilite` gains 0.0144 on
the summer fold and loses 0.0042 on the winter one. That is exactly the shape
the mechanism predicts — there is no irrigation pumping in December, so on a
winter fold a dryness feature can only dilute, while on the one fold whose
target window is actually summer it has something to explain. It is the same
argument, and the same shape, as the thermal block's original justification
below. **The horizon is Apr–Jul, so `agrilite` ships** — but the honest summary
is that this is a judgement about which fold can exercise the mechanism, not a
result that every fold agrees on.

Cold-start rows do **not** show a clean agronomic gain once the control is
correct (`dec_mar_2026`: 1.9200 noagri vs 1.9319 agrilite). An earlier draft
claimed otherwise; that came from a control arm contaminated with the raw
`w_sm` column, and is withdrawn.

One structural gain is independent of all this: the dryness driver is estimable
for **79.7% of meters at the real cutoff, against 52.6% for cooling
degree-days**. Soil moisture varies all year — wet winter, dry summer — while
`w_cdd22` is identically zero outside summer, so a meter whose history holds no
hot spell has no cooling slope at all. This lifts the coverage ceiling §8
records as a hard limit. And the two slopes disagree by sign the way the
mechanism predicts: mean `m_dry_beta` is **+0.020** across the irrigation
basins and **−0.014** across coastal-urban districts.

Two conclusions from the original A/B:

1. **The winter regression was an over-capacity artifact.** At 255 leaves the
   model overfits 65 extra columns; at 63 and below it does not, and external
   data helps on every fold. Do not evaluate these features at the old
   capacity.
2. **The gain is concentrated in summer** — 0.112 RMSLE on the hot fold versus
   0.010 on the winter one. That is the expected shape, and it is the season
   the actual horizon spans.

---

## 7. Bug found while wiring this up

`src/data.py::_split_lokasyon` used `parts[parts.shape[1] - 1]` for `ilce`.
`lokasyon` is ragged — `İZMİR>METROPOL>KONAK` is 3 levels, `MANİSA>KULA` is 2 —
and `str.split(expand=True)` right-pads short rows with `None`. So **every
Manisa row got `ilce = <NA>`: 327,616 rows, 27% of train**, with the district
name landing in `bolge` instead.

Consequences: `ilce` had 30 distinct values instead of 47; the `g_ilce`,
`g_ilce_guc` and `s_ilce` group priors were missing for all of Manisa. Fixed to
take the last *non-null* part. **The parquet cache must be rebuilt**
(`.venv/bin/python src/data.py`) or the old NA column persists.

This was found only because weather joins on `ilce` and a 27% NaN join is loud.

---

## 8. Limitations

**The cooling response cannot be fully validated.** `m_cdd_beta` needs a summer
*inside* the history window to be estimable, and a hot *validation* window to
be exercised. Coverage and quality by cutoff:

| cutoff | history | `m_cdd_beta` coverage | median beta | mean CDD in history |
|---|---|---|---|---|
| 2025-05-31 | 150 d | 32.8% | **−0.014** | 0.14 |
| 2025-07-31 | 211 d | 80.7% | +0.045 | 2.18 |
| 2025-11-30 | 333 d | 68.6% | +0.050 | 2.23 |
| **2026-03-31** (real) | 454 d | 52.6% | +0.040 | 1.42 |

At a 2025-05-31 cutoff the betas are noise with the wrong sign — history holds
mean CDD 0.14. That is why the summer fold is `aug_sep_2025` (cutoff
2025-07-31), the only configuration in this dataset satisfying both conditions.
Its horizon is 61 days, not 122, so its absolute score is not comparable to the
other folds; read it only as *do the cooling features work*.

No fold can reproduce the real cutoff's combination of 15 months of history
(including summer 2025) with an Apr–Jul target window. That gap is structural.

**Summer 2026 was cooler than 2025**, which invalidated the old
`season_check.py`:

| | Jul 2025 | Jul 2026 |
|---|---|---|
| district-mean temperature | 30.04 °C | 27.51 °C |
| district-mean CDD22 | 8.04 | 5.54 |
| Apr–Jul anomaly vs 2015–24 normal | +0.53 °C | −0.77 °C |

The original check compared predicted 2026 monthly means against 2025 actuals
and warned on a low Jul/May ratio — so it would have **passed a model that
copied 2025's ramp and failed the correct answer**. Rewritten to compare in log
space, control for mid-window meter commissioning, and scale the expectation by
the observed degree-day difference.

Current submission against that corrected expectation:

```
Jul-May ramp in log space
  2025 actual                : +0.647  (x1.91)
  2026 expected (weather-adj): +0.567  (x1.76)
  2026 predicted             : +0.452  (x1.57)
  shortfall vs expectation   : -0.115 log units
```

So of the 0.195 log-unit gap against raw 2025, **0.080 is genuinely explained
by the cooler summer** and ~0.115 is real under-ramping that remains open.

---

## 9. Considered and not used

**EPİAŞ Şeffaflık Platformu** (`seffaflik.epias.com.tr`) — national and regional
real-time consumption, free but requires registration and a TGT auth ticket
(an unauthenticated request returns `401 AUTH002`). It would provide a national
daily consumption index covering the blind horizon, useful as a level anchor
the frozen-at-cutoff model cannot otherwise have. Not implemented because it
needs credentials this pipeline does not have; `src/weather.py` is the template
if it is added later.

*Rechecked 2026-08-27:* still authenticated-only, and the CAS ticket flow was
tightened on 2025-12-01 (credentials now go in the POST body to
`cas.epias.com.tr/cas/v1/tickets`). There is no unauthenticated endpoint. The
rejection stands on access grounds alone — and the honesty caveat above would
apply doubly, since horizon-period national consumption is emphatically not
something a real 2026-03-31 forecast could see.

**MGM MEVBİS** — official Turkish station observations, but application/paid
access. Open-Meteo is free, scriptable and reproducible; MGM would only be
worth it for official provenance.

**TÜİK province statistics** — too slow-moving to inform 122 daily rows.

**Tourism arrivals** — monthly and province-level, too coarse for the coastal
districts (ÇEŞME, URLA, SEFERİHİSAR) where it would matter. `c_school_break`
is the cheap proxy actually used.

## 10. Candidate additions, assessed mechanism-first (2026-08-29)

The measured constraint that governs this whole section: **the bulk agronomic
block (27 columns) scored worse than none of it** — dilution at
`feature_fraction=0.7`. So a candidate has to earn its width, not just its
plausibility. Each entry below states in advance the measurement that kills it.

### The structural objection that applies to most of the list

Four of the six candidates are **static per district**. Any static
per-district scalar is a deterministic function of `ilce`, which is already a
categorical feature the tree can split on. For a district with history the
model can already learn any per-district constant, so such a column adds
**zero** information about warm meters. It can only earn its place two ways:

1. as an **interaction basis** — a continuous axis lets the tree express
   "ramp scales with X" in one split instead of learning 47 separate district
   ramps from few samples each; or
2. inside the **cold prior**, where an ordered axis lets a thin district borrow
   from its neighbours instead of falling back to the global mean.

Route (2) is the one we can actually measure cheaply and model-free, with the
five-cutoff harness in `analysis/`. It is also where the same argument just
paid off: making `guc` ordinal instead of 41 unrelated buckets bought −0.005 on
cold RMSLE (`src/features.py`, `PRIOR_ACTIVE_ORDINAL_GUC`). **Test every static candidate as a nested-prior
layer first, not as a model column.**

### Accept

**DSİ irrigation-scheme membership — groundwater share per district.** One
static column. This is the sharpest available test of the irrigation thesis,
because the thesis makes a falsifiable prediction the alternatives do not: only
*groundwater* pumping is an electricity load, so a district served by a
surface-water gravity scheme should ramp flat while a groundwater-dependent one
ramps steeply. Currently the evidence is a rainfall-response correlation
(−0.45) and a basin geography argument; this would make it mechanical.
*Kills it:* correlate district Jul−May ramp against groundwater share across the
47 districts. If |r| < 0.3 the thesis is weaker than §2b claims and the column
goes — and that failure is worth more than the column would have been.
*Cost:* DSİ publishes scheme boundaries as reports/maps; 47 districts is
hand-compilable, like `geo.py`. Check the licence before shipping.

**District population / urbanisation (TÜİK).** One static column, and the only
candidate that is a genuine *continuous ordering over districts* — which is
exactly the property that made ordinal `guc` work. It separates the
coastal-urban flat rampers from the basins on an axis the tree can interpolate
along.
*Kills it:* add it as a nested-prior layer at the five cutoffs. If it does not
beat the control at 4/5 like `tanim_len` did, drop it. Cheap, ~2 minutes.

### Accept cheaply, expect nothing

**Elevation (DEM).** Free — `geo.py` already holds the coordinates. But be
honest about the mechanism: the physically relevant quantity is **depth to
groundwater**, and surface elevation is a poor proxy for it (a high plateau can
have a shallow water table). Worth one run because it costs nothing.
*Kills it:* same nested-prior test; also correlate ramp steepness against
elevation partialling out the basin indicator.

### Reject

**District crop mix (TÜİK) — as a block.** The mechanism is real and it is the
best *story* on the list: cotton, sultana, olive and fig irrigate on genuinely
different calendars, so crop mix predicts the ramp's *shape*, not just its
level. But it is redundant with something we already have and that is fitted
from the data: **`s_ilce`, the district × month seasonal index, already encodes
the district's monthly shape**, learned rather than assumed.
*Would be reconsidered as ONE column*, not a per-crop block: a crop-weighted
monthly irrigation-requirement curve, `w_crop_water_demand[ilce, month]`.
*Kills it:* regress district Jul−May ramp on that curve after partialling out
`s_ilce`. If partial R² ≈ 0 — which is the expected outcome — it is a jury
exhibit, not a feature.

**NDVI (MODIS/Sentinel).** Rejected on cost-to-redundancy ratio, not on
mechanism. It is district × date and free, and it would be exogenous and
archival (so it covers the horizon, like ERA5). But it measures a *consequence*
of irrigation that `w_smd` (root-zone water deficit) already proxies, and the
per-meter `dry_beta` is already fitted against that. Adding a second correlated
block is precisely what the 27-column result warns against, and it carries by
far the highest engineering cost on the list (raster fetch, cloud masking,
district aggregation, a new Kaggle Dataset).
*Would be reconsidered* only if DSİ confirms the groundwater thesis and we then
want a within-season *intensity* signal.
*Kills it:* does a district × month NDVI anomaly add to the residual left by
`dry_beta`? If not, it was always just soil moisture.

**Electricity tariff change dates (EPDK).** Rejected on mechanism. The target
is consumption in kWh, not spend, so a tariff change reaches it only through
elasticity — and in-season irrigation demand is close to inelastic (you water
the crop or lose it). Structurally it is worse than that: a date-only covariate
is constant across every meter on a given date, so it can only shift the global
daily level, which `doy_sin/cos`, `month` and the calendar block already carry.
*Kills it:* regress the daily mean residual on tariff-change indicators —
expect nothing, at which point it has cost a column for a story.

### Summary

| candidate | mechanism | form | verdict |
|---|---|---|---|
| DSİ groundwater share | strongest; tests the thesis | 1 static col | **accept** |
| population / urbanisation | ordered district axis | 1 static col | **accept** |
| elevation (DEM) | weak proxy for water-table depth | 1 static col | accept, cheap |
| crop mix (TÜİK) | real but duplicated by `s_ilce` | 1 col if any | reject as a block |
| NDVI | consequence of irrigation, proxied by `w_smd` | district × date | reject |
| tariff dates (EPDK) | inelastic demand; date-only | 1 date col | reject |

Nothing here is expected to move the board much. The honest case for the two
accepts is that one of them (**DSİ**) converts the irrigation finding from a
correlational argument into a mechanical one, which is a jury asset and a
genuine analytical contribution — and that is the same basis on which
`agrilite` is already kept: decide it on narrative value, and say so rather
than claiming a gain the measurement does not support.
