"""External weather covariates for the 47 GDZ districts (Open-Meteo ERA5).

WHY THIS EXISTS
    EDA §4: July is 2.7x May and the 122-day horizon runs straight up the
    steepest seasonal gradient of the year. Without an exogenous driver the
    model must *extrapolate* that ramp from doy_sin/doy_cos and a per-meter
    month profile. Temperature is the actual physical cause, and it is
    observable for every date in the horizon.

SOURCE / CREDIT  (must be reproduced in the notebook's credits section)
    Open-Meteo Historical Weather API -- https://open-meteo.com/
    ERA5 / ERA5-Land reanalysis, Copernicus Climate Change Service (C3S) / ECMWF.
    Licence CC BY 4.0. Free, no API key.

LEAKAGE CONTRACT -- read before adding anything here
    Everything in this module is a function of (district, calendar date) ONLY.
    It never touches `tuketim`. That is what makes it safe to join directly
    onto any row at any cutoff, exactly like `month` or `is_weekend`:

      * The project's "no short lags" rule bans lags OF THE
        TARGET, because no actuals arrive during the horizon. Weather lags are
        a different object -- the archive covers every horizon date, so
        `w_tmean_7d` on 2026-07-15 is genuinely available at scoring time.
      * Rolling windows here are computed on the weather panel, never per
        meter, so no cutoff is involved and no target value can flow in.
      * The climatology baseline is pinned to 2015-2024, entirely BEFORE the
        competition data, so anomalies cannot drift with the fitted window.

    Anything target-derived (e.g. a per-meter kWh-per-CDD sensitivity) does
    NOT belong here. It belongs in features.meter_features(), which is frozen
    at a cutoff and driven by samples.py. See features.py: m_cdd_beta.

    src/check_leakage.py asserts the first property mechanically.
"""
import argparse
import json
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import geo
from config import DATE, EXTERNAL, INTERIM, TEST_END, find_input

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# 60 days of lead-in before TRAIN_START so the 14/30-day rolling windows are
# fully populated on the very first training date.
MODEL_START = "2024-11-01"
MODEL_END = TEST_END

# Climatology baseline: fixed, and entirely before the competition window so
# "hotter than normal" means the same thing in train and in test.
CLIM_START = "2015-01-01"
CLIM_END = "2024-12-31"

DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "apparent_temperature_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "shortwave_radiation_sum",
    "wind_speed_10m_max",
    "daylight_duration",
]
CLIM_VARS = ["temperature_2m_mean", "temperature_2m_max"]

# Agronomic block, fetched separately so adding it never re-downloads the
# thermal panel above. WHY: district-level regressions show the Aegean summer
# ramp tracks DRYNESS far better than heat -- corr(ramp, rain response) = -0.45
# vs corr(ramp, cooling response) = +0.15. The hardest-ramping districts
# (BEYDAG, KINIK, ALASEHIR, KIRAZ, SARUHANLI, TIRE) are the Kucuk Menderes and
# Gediz irrigation basins; the flattest (GUZELBAHCE, BALCOVA, NARLIDERE) are
# coastal-urban, where an AC-driven story would predict the opposite ordering.
# So the physical driver of the horizon is irrigation pumping, and its
# covariate is root-zone water, not temperature.
AGRI_VARS = [
    "et0_fao_evapotranspiration",      # FAO-56 reference evapotranspiration
    "soil_moisture_0_to_100cm_mean",   # root zone -- what a pump actually chases
    "vapour_pressure_deficit_max",     # atmospheric demand on the crop
    "sunshine_duration",
]
# Normals for the agronomic block need the same fixed pre-competition baseline
# as the thermal one, for the same reason (see CLIM_START).
ACLIM_VARS = ["et0_fao_evapotranspiration", "precipitation_sum",
              "soil_moisture_0_to_100cm_mean"]
SMD_SCALE = 40.0   # see derive_agri(); puts w_smd on the same spread as w_cdd22

RENAME = {
    "temperature_2m_max": "w_tmax",
    "temperature_2m_min": "w_tmin",
    "temperature_2m_mean": "w_tmean",
    "apparent_temperature_max": "w_app_tmax",
    "apparent_temperature_mean": "w_app_tmean",
    "relative_humidity_2m_mean": "w_rh",
    "precipitation_sum": "w_precip",
    "shortwave_radiation_sum": "w_rad",
    "wind_speed_10m_max": "w_wind",
    "daylight_duration": "w_daylight",
    "et0_fao_evapotranspiration": "w_et0",
    "soil_moisture_0_to_100cm_mean": "w_sm",
    "vapour_pressure_deficit_max": "w_vpd",
    "sunshine_duration": "w_sun",
}

def _cache(name):
    """Where to read a cached panel from, and where build() would write one.

    In order: a local rebuild in data/interim/, the copy the repository ships
    in data/external/, then a Kaggle Dataset attached under /kaggle/input. On
    Kaggle INTERIM is /kaggle/working, which starts empty, and EXTERNAL does
    not exist. If none is found, the answer is the path build() downloads
    into. build() only ever writes to data/interim/, never over the shipped
    copy.
    """
    local = INTERIM / name
    if local.is_file():
        return local
    shipped = EXTERNAL / name
    if shipped.is_file():
        return shipped
    attached = find_input(name)
    return attached if attached is not None else local


def _resolve_caches():
    global DAILY_CACHE, CLIM_CACHE, AGRI_CACHE, AGRI_CLIM_CACHE
    DAILY_CACHE = _cache("weather_daily.parquet")
    CLIM_CACHE = _cache("weather_clim.parquet")
    AGRI_CACHE = _cache("weather_agri.parquet")
    AGRI_CLIM_CACHE = _cache("weather_agri_clim.parquet")


_resolve_caches()

# Open-Meteo's free tier meters by call *weight* (locations x days x variables),
# not by call count, so a few fat requests trip the limiter faster than many
# thin ones. Small chunks + a real pause is what actually gets through.
CHUNK = 3          # districts per request
PAUSE = 5.0        # seconds between requests; be a good citizen
PARTS = INTERIM / "_wx_parts"   # per-chunk checkpoints so a 429 is resumable


# ------------------------------------------------------------------ fetching
def _get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or i == tries - 1:
                raise
            # 429 is a quota window, not a blip -- wait it out properly.
            wait = min(300, 20 * 2 ** i)
            print(f"    rate limited, sleeping {wait}s ({i + 1}/{tries - 1})")
            time.sleep(wait)
        except Exception as exc:                                # noqa: BLE001
            if i == tries - 1:
                raise
            wait = 2 ** i
            print(f"    retry {i + 1}/{tries - 1} in {wait}s ({exc})")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _fetch_chunk(rows, start, end, variables):
    q = urllib.parse.urlencode({
        "latitude": ",".join(f"{r.lat}" for r in rows),
        "longitude": ",".join(f"{r.lon}" for r in rows),
        "start_date": start,
        "end_date": end,
        "daily": ",".join(variables),
        "timezone": "Europe/Istanbul",
    })
    payload = _get(f"{ARCHIVE_URL}?{q}")
    if isinstance(payload, dict):          # single-location responses aren't listed
        payload = [payload]
    if len(payload) != len(rows):
        raise RuntimeError(f"asked for {len(rows)} locations, got {len(payload)}")
    out = []
    # Open-Meteo preserves request order, which is how each block is matched
    # back to its district.
    for row, block in zip(rows, payload):
        d = pd.DataFrame(block["daily"])
        d = d.rename(columns={"time": DATE, **RENAME})
        d[DATE] = pd.to_datetime(d[DATE])
        d.insert(0, "ilce", row.ilce)
        out.append(d)
    return out


def fetch(start, end, variables, label=""):
    """Chunked download with on-disk checkpoints.

    Each chunk is written to data/interim/_wx_parts/ as soon as it lands, so a
    rate-limit failure halfway through costs only the remaining chunks -- rerun
    the script and it picks up where it stopped.
    """
    PARTS.mkdir(parents=True, exist_ok=True)
    pts = geo.as_frame()
    chunks = [pts.iloc[i:i + CHUNK] for i in range(0, len(pts), CHUNK)]
    parts, fetched = [], 0
    for n, ch in enumerate(chunks, 1):
        ckpt = PARTS / f"{label}_{n:03d}.parquet"
        if ckpt.exists():
            parts.append(pd.read_parquet(ckpt))
            continue
        if fetched:
            time.sleep(PAUSE)
        print(f"  [{label}] chunk {n}/{len(chunks)}: {', '.join(ch.ilce)}")
        got = pd.concat(_fetch_chunk(list(ch.itertuples()), start, end, variables),
                        ignore_index=True)
        got.to_parquet(ckpt, index=False)
        parts.append(got)
        fetched += 1
    if fetched == 0:
        print(f"  [{label}] all {len(chunks)} chunks already cached")
    out = pd.concat(parts, ignore_index=True).sort_values(["ilce", DATE])
    return out.reset_index(drop=True)


# ------------------------------------------------------------- climatology
def build_climatology(clim):
    """Per (district, day-of-year) normal temperature, 2015-2024.

    Smoothed with a centred 15-day circular window -- a raw per-doy mean over
    10 samples is far too noisy to subtract from a single day's reading.
    """
    c = clim.copy()
    c["doy"] = c[DATE].dt.dayofyear.clip(upper=365)
    norm = (c.groupby(["ilce", "doy"], observed=True)[["w_tmean", "w_tmax"]]
              .mean().reset_index())
    sm = []
    for ilce, g in norm.groupby("ilce", observed=True):
        g = g.sort_values("doy")
        # wrap the year so 1 Jan and 31 Dec smooth into each other
        tripled = pd.concat([g, g, g], ignore_index=True)
        r = tripled[["w_tmean", "w_tmax"]].rolling(15, center=True, min_periods=1).mean()
        mid = r.iloc[len(g):2 * len(g)].reset_index(drop=True)
        sm.append(pd.DataFrame({
            "ilce": ilce,
            "doy": g["doy"].to_numpy(),
            "w_tmean_norm": mid["w_tmean"].to_numpy(),
            "w_tmax_norm": mid["w_tmax"].to_numpy(),
        }))
    return pd.concat(sm, ignore_index=True)


def build_agri_climatology(clim):
    """Per (district, day-of-year) normal ET0 / rain / root-zone moisture.

    Also returns a per-district `w_sm_ref`: the 90th percentile of root-zone
    soil moisture over 2015-2024, used as a field-capacity proxy so a deficit
    can be expressed as "how far below a full profile is this soil today".
    Percentile rather than max, because a single saturated flood day is not
    field capacity.
    """
    c = clim.copy()
    c["doy"] = c[DATE].dt.dayofyear.clip(upper=365)
    cols = ["w_et0", "w_precip", "w_sm"]
    norm = c.groupby(["ilce", "doy"], observed=True)[cols].mean().reset_index()
    sm = []
    for ilce, g in norm.groupby("ilce", observed=True):
        g = g.sort_values("doy")
        tripled = pd.concat([g, g, g], ignore_index=True)
        r = tripled[cols].rolling(15, center=True, min_periods=1).mean()
        mid = r.iloc[len(g):2 * len(g)].reset_index(drop=True)
        out = pd.DataFrame({"ilce": ilce, "doy": g["doy"].to_numpy()})
        for col in cols:
            out[f"{col}_norm"] = mid[col].to_numpy()
        sm.append(out)
    norm = pd.concat(sm, ignore_index=True)
    ref = (c.groupby("ilce", observed=True)["w_sm"].quantile(0.90)
             .rename("w_sm_ref").reset_index())
    return norm.merge(ref, on="ilce", how="left")


def derive_agri(w, agri_norm):
    """Irrigation-demand covariates. Pure functions of (ilce, tarih).

    The framing mirrors the degree-day block above and for the same reason: a
    per-meter beta multiplied by an ABSOLUTE seasonal quantity double-counts
    the season, because `naive_log` already encodes the usual level for the
    time of year. So each driver ships with an `_excess` twin measured against
    the 2015-2024 normal, and that is the term the uplift uses.
    """
    w = w.sort_values(["ilce", DATE]).reset_index(drop=True)
    w["doy"] = w[DATE].dt.dayofyear.clip(upper=365)
    w = w.merge(agri_norm, on=["ilce", "doy"], how="left")

    # --- root-zone deficit: how far below a full profile the soil sits ------
    # SMD_SCALE only sets the units of the driver. features.py fits a per-meter
    # slope on it and multiplies that slope back by the same column, so the
    # product is scale-free -- but BETA_SHRINK_LAMBDA and the beta clips are
    # NOT, and there is one of each shared across all drivers. Scaling here so
    # std(w_smd) ~= std(w_cdd22) (0.074 m3/m3 * 40 = 2.96 vs 2.81) is what lets
    # those constants keep a single meaning. Raw volumetric units would put the
    # shrinkage weight ss/(ss+30) near zero and collapse every meter onto its
    # group slope.
    w["w_smd"] = (w["w_sm_ref"] - w["w_sm"]).clip(lower=0) * SMD_SCALE
    w["w_smd_norm"] = (w["w_sm_ref"] - w["w_sm_norm"]).clip(lower=0) * SMD_SCALE
    w["w_smd_excess"] = w["w_smd"] - w["w_smd_norm"]
    w["w_sm_anom"] = w["w_sm"] - w["w_sm_norm"]

    # --- water balance: what the crop lost minus what the sky returned ------
    g = w.groupby("ilce", observed=True)
    need = w["w_et0"] - w["w_precip"]
    need_norm = w["w_et0_norm"] - w["w_precip_norm"]
    for win in (7, 30, 60):
        w[f"w_wdef{win}"] = (need.groupby(w["ilce"], observed=True)
                             .transform(lambda s, win=win:
                                        s.rolling(win, min_periods=1).sum())
                             .clip(lower=0))
        w[f"w_wdef{win}_norm"] = (need_norm.groupby(w["ilce"], observed=True)
                                  .transform(lambda s, win=win:
                                             s.rolling(win, min_periods=1).sum())
                                  .clip(lower=0))
        w[f"w_wdef{win}_excess"] = w[f"w_wdef{win}"] - w[f"w_wdef{win}_norm"]
        w = w.drop(columns=[f"w_wdef{win}_norm"])

    for col in ("w_et0", "w_vpd"):
        for win in (7, 30):
            w[f"{col}_{win}d"] = g[col].transform(
                lambda s, win=win: s.rolling(win, min_periods=1).mean())
    w["w_et0_anom"] = w["w_et0"] - w["w_et0_norm"]

    # --- dry spell: consecutive days under 1 mm -----------------------------
    dry = (w["w_precip"] < 1.0)
    blocks = (~dry).groupby(w["ilce"], observed=True).cumsum()
    w["w_dry_run"] = dry.groupby([w["ilce"], blocks]).cumsum().astype("int16")

    w["w_sun"] = w["w_sun"] / 3600.0
    return w.drop(columns=["doy", "w_et0_norm", "w_precip_norm", "w_sm_norm",
                           "w_sm_ref", "w_smd_norm"])


# ---------------------------------------------------------------- derived
def derive(daily, clim_norm):
    """Add degree-days, thermal-inertia windows, heatwave runs, anomalies.

    Every column below is a pure function of (ilce, tarih). No target, no
    cutoff, no meter.
    """
    w = daily.sort_values(["ilce", DATE]).reset_index(drop=True).copy()

    # --- degree days: the physical driver of HVAC load ---------------------
    # 22C for cooling matches Turkish practice better than the US 18C/65F;
    # both bases are kept and the model can pick.
    w["w_cdd22"] = (w["w_tmean"] - 22.0).clip(lower=0)
    w["w_cdd18"] = (w["w_tmean"] - 18.0).clip(lower=0)
    w["w_hdd18"] = (18.0 - w["w_tmean"]).clip(lower=0)
    w["w_hdd15"] = (15.0 - w["w_tmean"]).clip(lower=0)
    # apparent-temperature CDD: humidity-aware, matters on the Aegean coast
    w["w_cdd_app"] = (w["w_app_tmean"] - 22.0).clip(lower=0)

    # --- thermal inertia: buildings integrate heat over days, not hours ----
    g = w.groupby("ilce", observed=True)
    for col in ("w_tmean", "w_cdd22", "w_rad"):
        for win in (3, 7, 14, 30):
            w[f"{col}_{win}d"] = g[col].transform(
                lambda s, win=win: s.rolling(win, min_periods=1).mean())

    # --- heatwave: consecutive days at/above 32C, inclusive of today -------
    hot = (w["w_tmax"] >= 32.0)
    blocks = (~hot).groupby(w["ilce"], observed=True).cumsum()
    w["w_hot_run"] = hot.groupby([w["ilce"], blocks]).cumsum().astype("int16")
    cold = (w["w_tmin"] <= 5.0)
    cblocks = (~cold).groupby(w["ilce"], observed=True).cumsum()
    w["w_cold_run"] = cold.groupby([w["ilce"], cblocks]).cumsum().astype("int16")

    # --- anomaly vs 2015-2024 normal --------------------------------------
    w["doy"] = w[DATE].dt.dayofyear.clip(upper=365)
    w = w.merge(clim_norm, on=["ilce", "doy"], how="left")
    w["w_tmean_anom"] = w["w_tmean"] - w["w_tmean_norm"]
    w["w_tmax_anom"] = w["w_tmax"] - w["w_tmax_norm"]
    w["w_tmean_anom_7d"] = w.groupby("ilce", observed=True)["w_tmean_anom"].transform(
        lambda s: s.rolling(7, min_periods=1).mean())

    # Degree-days the district would see in a NORMAL year on this date, and
    # today's excess over that. The excess is the half a seasonal month-profile
    # cannot already know: `naive_log` in features.py encodes the usual level
    # for the time of year, so only the departure from normal is new
    # information. Multiplying a per-meter beta by the ABSOLUTE degree-day
    # instead double-counts the season -- it inflated winter predictions ~20x
    # and cost 0.22 RMSLE before this was fixed.
    w["w_cdd22_norm"] = (w["w_tmean_norm"] - 22.0).clip(lower=0)
    w["w_hdd18_norm"] = (18.0 - w["w_tmean_norm"]).clip(lower=0)
    w["w_cdd_excess"] = w["w_cdd22"] - w["w_cdd22_norm"]
    w["w_hdd_excess"] = w["w_hdd18"] - w["w_hdd18_norm"]

    w = w.drop(columns=["doy", "w_tmax_norm"])

    # daylight in hours reads better in feature-importance plots than seconds
    w["w_daylight"] = w["w_daylight"] / 3600.0
    return w


WEATHER_COLS = None   # populated on first load; see columns()


def columns(w=None):
    """The w_* feature columns, in a stable order."""
    global WEATHER_COLS
    if w is not None:
        WEATHER_COLS = [c for c in w.columns if c.startswith("w_")]
    if WEATHER_COLS is None:
        WEATHER_COLS = [c for c in load().columns if c.startswith("w_")]
    return WEATHER_COLS


_CACHE = None


def load(rebuild=False):
    """The derived district x date weather panel. Cached in memory and on disk."""
    global _CACHE
    if _CACHE is not None and not rebuild:
        return _CACHE
    if not DAILY_CACHE.exists() or not CLIM_CACHE.exists():
        raise FileNotFoundError(
            f"{DAILY_CACHE.name} / {CLIM_CACHE.name} missing.\n"
            "  local : the repository ships them in data/external/; if they are gone,\n"
            "          `.venv/bin/python src/weather.py` downloads them to data/interim/.\n"
            "  Kaggle: attach all four weather_*.parquet as a Dataset; find_input()\n"
            "          locates them by name, so the Dataset slug does not matter.\n"
            "          Do NOT build() on Kaggle -- 47 districts x 10y of climatology\n"
            "          exceeds Open-Meteo's free quota (429), and every Save & Run\n"
            "          All starts with an empty /kaggle/working, so it never sticks."
        )
    if not AGRI_CACHE.exists() or not AGRI_CLIM_CACHE.exists():
        raise FileNotFoundError(
            f"{AGRI_CACHE.name} / {AGRI_CLIM_CACHE.name} missing.\n"
            "  local : restore data/external/, or run `.venv/bin/python src/weather.py`.\n"
            "  Kaggle: attach them in the same Dataset as the thermal panels --\n"
            "          all four are required, see the note above."
        )
    daily = pd.read_parquet(DAILY_CACHE)
    clim = pd.read_parquet(CLIM_CACHE)
    w = derive(daily, clim)
    agri = pd.read_parquet(AGRI_CACHE)
    w = w.merge(agri, on=["ilce", DATE], how="left")
    _CACHE = derive_agri(w, pd.read_parquet(AGRI_CLIM_CACHE))
    columns(_CACHE)
    return _CACHE


def build(force=False):
    INTERIM.mkdir(parents=True, exist_ok=True)
    geo.check()
    if force and PARTS.exists():
        for p in PARTS.glob("*.parquet"):
            p.unlink()
    if force or not DAILY_CACHE.exists():
        print(f"Fetching daily weather {MODEL_START} -> {MODEL_END} "
              f"for {len(geo.DISTRICT_COORDS)} districts")
        d = fetch(MODEL_START, MODEL_END, DAILY_VARS, label="daily")
        d.to_parquet(INTERIM / "weather_daily.parquet", index=False)
        print(f"  -> {INTERIM / 'weather_daily.parquet'}  {d.shape}")
    if force or not CLIM_CACHE.exists():
        print(f"Fetching climatology {CLIM_START} -> {CLIM_END}")
        c = fetch(CLIM_START, CLIM_END, CLIM_VARS, label="clim")
        norm = build_climatology(c)
        norm.to_parquet(INTERIM / "weather_clim.parquet", index=False)
        print(f"  -> {INTERIM / 'weather_clim.parquet'}  {norm.shape}")
    if force or not AGRI_CACHE.exists():
        print(f"Fetching agronomic daily {MODEL_START} -> {MODEL_END}")
        a = fetch(MODEL_START, MODEL_END, AGRI_VARS, label="agri")
        a.to_parquet(INTERIM / "weather_agri.parquet", index=False)
        print(f"  -> {INTERIM / 'weather_agri.parquet'}  {a.shape}")
    if force or not AGRI_CLIM_CACHE.exists():
        print(f"Fetching agronomic climatology {CLIM_START} -> {CLIM_END}")
        ac = fetch(CLIM_START, CLIM_END, ACLIM_VARS, label="aclim")
        anorm = build_agri_climatology(ac)
        anorm.to_parquet(INTERIM / "weather_agri_clim.parquet", index=False)
        print(f"  -> {INTERIM / 'weather_agri_clim.parquet'}  {anorm.shape}")
    _resolve_caches()
    return load(rebuild=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    a = ap.parse_args()
    w = build(force=a.force)
    print(f"\nweather panel: {w.shape}  {w[DATE].min().date()} -> {w[DATE].max().date()}")
    print(f"districts: {w.ilce.nunique()}   features: {len(columns(w))}")
    miss = w[columns(w)].isna().sum()
    print("NaNs:", "none" if miss.sum() == 0 else miss[miss > 0].to_dict())
    print("\nİzmir/Konak monthly mean tmean & CDD22:")
    k = w[w.ilce == "KONAK"].set_index(DATE)
    print(k[["w_tmean", "w_cdd22"]].resample("ME").mean().tail(12).round(2).to_string())
