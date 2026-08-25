"""Feature builder.

Contract: `build(hist, frame, cutoff)` where
  hist  = all observed rows with tarih <= cutoff  (has `tuketim`)
  frame = rows to predict, tarih > cutoff         (no `tuketim` needed)

Because the test horizon is 1..122 days past the last observation and no
intermediate actuals ever arrive, NO short lag features are usable at predict
time. Every meter-level signal is therefore an aggregate frozen at the cutoff.
The same function serves validation and the real test, so a fold cannot
accidentally see the future.
"""
import numpy as np
import pandas as pd

import calendar_tr as CAL
import weather as W
from config import DATE, ID, TARGET

LOG = "lt"  # log1p(target)

# The Turkish working calendar (statutory holidays, arefe half-days,
# administrative-leave bridges, bayram distance, school break) now lives in
# calendar_tr.py -- a flat holiday list could not express the 9-day Kurban
# block that sits inside the horizon. Weather covariates live in weather.py.
# Both are pure functions of (date) / (district, date): see the leakage
# contract at the top of weather.py.

CAT_COLS = ["il", "bolge", "ilce", "lokasyon",
            "tanim_p3", "tanim_p4", "tanim_p5", "tanim_p6"]

GROUP_KEYS = [
    ("guc",),
    ("ilce",),
    ("tanim_p6",),
    ("tanim_p5",),
    ("tanim_p4",),
    ("tanim_p6", "guc"),
    ("ilce", "guc"),
]

WINDOWS = (7, 28, 91, 182, 365)


# ---------------------------------------------------------------- calendar
def add_calendar(df, cutoff, cal=None):
    d = df[DATE]
    df["month"] = d.dt.month.astype("int8")
    df["day"] = d.dt.day.astype("int8")
    df["dow"] = d.dt.dayofweek.astype("int8")
    df["doy"] = d.dt.dayofyear.astype("int16")
    df["week"] = d.dt.isocalendar().week.astype("int16")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["days_ahead"] = (d - pd.Timestamp(cutoff)).dt.days.astype("int16")
    # smooth annual seasonality
    ang = 2 * np.pi * df["doy"] / 365.25
    df["doy_sin"], df["doy_cos"] = np.sin(ang), np.cos(ang)
    angw = 2 * np.pi * df["dow"] / 7.0
    df["dow_sin"], df["dow_cos"] = np.sin(angw), np.cos(angw)

    # Turkish working calendar: c_* columns, keyed on date alone.
    cal = CAL.load() if cal is None else cal
    df = df.merge(cal, on=DATE, how="left")
    # `is_holiday` kept under its original name so existing analysis/notebook
    # references and saved models keep resolving.
    df["is_holiday"] = df["c_is_holiday"].fillna(0).astype("int8")
    return df


# ----------------------------------------------------------------- weather
def add_weather(df, wx=None):
    """Join the exogenous district x date weather panel.

    Safe at any cutoff: every column is a function of (ilce, tarih) only and
    the ERA5 archive covers the full horizon, so these are observed values at
    scoring time rather than forecasts. See weather.py's leakage contract.
    """
    wx = W.load() if wx is None else wx
    before = len(df)
    df = df.merge(wx, on=["ilce", DATE], how="left")
    assert len(df) == before, "weather join changed row count -- duplicate keys"
    return df


# ------------------------------------------------------------ meter level
def meter_features(hist, cutoff):
    """One row per meter: level, dispersion, recency, seasonal profile."""
    cutoff = pd.Timestamp(cutoff)
    h = hist.copy()
    h[LOG] = np.log1p(h[TARGET])

    g = h.groupby(ID, observed=True)
    out = g.agg(
        m_lt_mean=(LOG, "mean"),
        m_lt_med=(LOG, "median"),
        m_lt_std=(LOG, "std"),
        m_lt_min=(LOG, "min"),
        m_lt_max=(LOG, "max"),
        m_raw_mean=(TARGET, "mean"),
        m_raw_med=(TARGET, "median"),
        m_n_obs=(LOG, "size"),
        m_first=(DATE, "min"),
        m_last=(DATE, "max"),
    )
    out["m_zero_frac"] = g[TARGET].apply(lambda s: float((s == 0).mean()))
    out["m_age_days"] = (cutoff - out["m_first"]).dt.days
    out["m_stale_days"] = (cutoff - out["m_last"]).dt.days
    out["m_coverage"] = out["m_n_obs"] / out["m_age_days"].clip(lower=1)

    # trailing windows -- recency-weighted level
    for w in WINDOWS:
        sl = h[h[DATE] > cutoff - pd.Timedelta(days=w)]
        agg = sl.groupby(ID, observed=True)[LOG].agg(["mean", "std", "size"])
        out[f"m_lt_mean_{w}"] = agg["mean"]
        out[f"m_lt_std_{w}"] = agg["std"]
        out[f"m_n_{w}"] = agg["size"].fillna(0)

    # trend: recent level vs older level
    out["m_trend_28_365"] = out["m_lt_mean_28"] - out["m_lt_mean_365"]
    out["m_trend_91_365"] = out["m_lt_mean_91"] - out["m_lt_mean_365"]

    # per-meter month profile, expressed as a deviation from the meter's own
    # mean so it can be applied to any target month.
    hm = h.assign(month=h[DATE].dt.month)
    mm = hm.groupby([ID, "month"], observed=True)[LOG].mean().rename("m_month_lt")
    mm = mm.reset_index().merge(
        out["m_lt_mean"].rename("_base").reset_index(), on=ID, how="left"
    )
    mm["m_month_dev"] = mm["m_month_lt"] - mm["_base"]
    month_prof = mm[[ID, "month", "m_month_lt", "m_month_dev"]]

    # per-meter day-of-week profile (deviation)
    hd = h.assign(dow=h[DATE].dt.dayofweek)
    dd = hd.groupby([ID, "dow"], observed=True)[LOG].mean().rename("m_dow_lt")
    dd = dd.reset_index().merge(
        out["m_lt_mean"].rename("_base").reset_index(), on=ID, how="left"
    )
    dd["m_dow_dev"] = dd["m_dow_lt"] - dd["_base"]
    dow_prof = dd[[ID, "dow", "m_dow_dev"]]

    out = out.drop(columns=["m_first", "m_last"])
    return out.reset_index(), month_prof, dow_prof


# ------------------------------------------------- weather response (m_/g_)
# UNLIKE everything in weather.py, these ARE derived from the target, so they
# are subject to the project's central rule: they may only ever be computed
# from `hist` (rows at or before the cutoff) and they reach training rows
# exclusively through samples.build_training_frame's rolling origins.
#
# What they buy: at the real cutoff (2026-03-31) history spans 15 months and
# therefore contains the whole of summer 2025. Every warm meter has already
# revealed how many kWh it adds per cooling degree-day. That converts the
# July ramp from an extrapolation into a measured per-meter coefficient.

# driver name -> (absolute degree-day column, departure-from-normal column).
# Betas are fitted against the ABSOLUTE column (that is the physical response:
# kWh per degree-day). They are applied to the EXCESS column when correcting
# `naive_log`, because that baseline already contains the normal seasonal
# shape -- see the note in weather.derive().
DRIVERS = {"cdd": "w_cdd22", "hdd": "w_hdd18"}
EXCESS = {"cdd": "w_cdd_excess", "hdd": "w_hdd_excess"}


def _ols_slope(df, keys, x, y, min_n=45, min_var=0.5):
    """Closed-form OLS slope of y on x within each group.

    Returned as NaN where the group is too short or the driver barely varies
    (a meter whose history is all winter has no cooling response to measure).
    NaN is the signal for the hierarchical fallback in build().
    """
    d = df[list(keys) + [x, y]].dropna()
    d = d.assign(_xy=d[x] * d[y], _xx=d[x] * d[x])
    a = d.groupby(list(keys), observed=True).agg(
        n=(x, "size"), sx=(x, "sum"), sy=(y, "sum"),
        sxy=("_xy", "sum"), sxx=("_xx", "sum"),
    )
    cov = a["sxy"] - a["sx"] * a["sy"] / a["n"]
    ss = a["sxx"] - a["sx"] ** 2 / a["n"]
    slope = cov / ss.replace(0, np.nan)
    ok = (a["n"] >= min_n) & (ss / a["n"] >= min_var)
    return slope.where(ok)


def weather_betas(hist, wx, prefix, keys=(ID,), min_n=45):
    """Per-group sensitivity of log consumption to cooling/heating degree-days.

    hist must already be restricted to <= cutoff by the caller.
    """
    cols = list(dict.fromkeys(list(keys) + ["ilce", DATE, TARGET]))
    h = hist[[c for c in cols if c in hist.columns]].copy()
    h[LOG] = np.log1p(h[TARGET])
    h = h.merge(wx[["ilce", DATE] + list(DRIVERS.values())],
                on=["ilce", DATE], how="left")

    out = None
    for name, driver in DRIVERS.items():
        s = _ols_slope(h, keys, driver, LOG, min_n=min_n).rename(f"{prefix}_{name}_beta")
        out = s.to_frame() if out is None else out.join(s, how="outer")
    return out.reset_index()


# --------------------------------------------------- hierarchy / cold start
def group_features(hist, meta, cutoff):
    """Smoothed group means of log level, from history only (no leakage:
    every value is strictly prior to the cutoff)."""
    h = hist.copy()
    h[LOG] = np.log1p(h[TARGET])
    per_meter = h.groupby(ID, observed=True)[LOG].mean().rename("lvl").reset_index()
    per_meter = per_meter.merge(meta.drop_duplicates(subset=[ID]), on=ID, how="left")
    prior = per_meter["lvl"].mean()

    tables = {}
    for keys in GROUP_KEYS:
        name = "g_" + "_".join(keys)
        agg = per_meter.groupby(list(keys), observed=True)["lvl"].agg(["mean", "size"])
        k = 10.0  # smoothing strength, in "number of meters"
        agg[name] = (agg["mean"] * agg["size"] + prior * k) / (agg["size"] + k)
        agg[f"{name}_n"] = agg["size"]
        tables[keys] = agg[[name, f"{name}_n"]].reset_index()

    # group x month seasonal index -- lets cold meters inherit the summer ramp
    hm = h.assign(month=h[DATE].dt.month)
    base = hm.groupby(ID, observed=True)[LOG].mean().rename("_b")
    hm = hm.merge(base, on=ID, how="left")
    hm["dev"] = hm[LOG] - hm["_b"]
    missing = [c for c in meta.columns if c != ID and c not in hm.columns]
    if missing:
        hm = hm.merge(meta[[ID] + missing], on=ID, how="left")
    seas = {}
    for keys in [("ilce",), ("guc",)]:
        name = "s_" + "_".join(keys)
        t = hm.groupby(list(keys) + ["month"], observed=True)["dev"].mean().rename(name)
        seas[keys] = t.reset_index()
    glob = hm.groupby("month")["dev"].mean().rename("s_global").reset_index()
    return tables, seas, glob, prior


META_COLS = [ID, "guc", "lokasyon", "il", "bolge", "ilce", "lok_depth",
             "tanim_p3", "tanim_p4", "tanim_p5", "tanim_p6", "tanim_len"]


BETA_FALLBACK = [("tanim_p6", "guc"), ("ilce", "guc"), ("guc",)]


def build(hist, frame, cutoff, meta=None, wx=None, cal=None):
    """Assemble the full design matrix for `frame`."""
    cutoff = pd.Timestamp(cutoff)
    # Runtime guard for the project's central rule. Every target-derived
    # feature below reads `hist`; if a caller ever hands in rows past the
    # cutoff, the resulting model backtests beautifully and scores nothing.
    # Cheap to check, and it has caught this exact mistake before.
    if len(hist) and hist[DATE].max() > cutoff:
        raise ValueError(
            f"hist reaches {hist[DATE].max().date()}, past cutoff {cutoff.date()} "
            "-- features would leak the target (see CLAUDE.md rule 1)"
        )
    if len(frame) and frame[DATE].min() <= cutoff:
        raise ValueError(
            f"frame starts {frame[DATE].min().date()}, at or before cutoff "
            f"{cutoff.date()} -- rows must be strictly after the cutoff"
        )
    if meta is None:
        # metadata is static per meter and identical in train/test -- safe to
        # take from both frames.
        meta = (
            pd.concat([hist[META_COLS], frame[META_COLS]])
            .drop_duplicates(subset=[ID])
            .reset_index(drop=True)
        )
    wx = W.load() if wx is None else wx

    mf, month_prof, dow_prof = meter_features(hist, cutoff)
    tables, seas, glob, prior = group_features(hist, meta, cutoff)
    mbeta = weather_betas(hist, wx, "m", keys=(ID,))

    X = frame.copy()
    X = add_calendar(X, cutoff, cal)
    X = add_weather(X, wx)
    X = X.merge(mf, on=ID, how="left")
    X = X.merge(mbeta, on=ID, how="left")
    for keys in BETA_FALLBACK:
        gb = weather_betas(hist, wx, "g_" + "_".join(keys), keys=keys, min_n=200)
        X = X.merge(gb, on=list(keys), how="left")
    X = X.merge(month_prof, on=[ID, "month"], how="left")
    X = X.merge(dow_prof, on=[ID, "dow"], how="left")

    for keys, tbl in tables.items():
        X = X.merge(tbl, on=list(keys), how="left")
    for keys, tbl in seas.items():
        X = X.merge(tbl, on=list(keys) + ["month"], how="left")
    X = X.merge(glob, on="month", how="left")

    # Defragment once here: the merges above leave the block manager in many
    # small pieces, and the scalar assignments below would each trigger a
    # PerformanceWarning against a 140-column frame.
    X = X.copy()

    X["is_cold"] = X["m_lt_mean"].isna().astype("int8")
    X["log_guc"] = np.log1p(X["guc"])

    # Best available level estimate, falling back down the hierarchy.
    fallback = (
        X["g_tanim_p6_guc"]
        .fillna(X["g_tanim_p6"])
        .fillna(X["g_tanim_p5"])
        .fillna(X["g_ilce_guc"])
        .fillna(X["g_guc"])
        .fillna(prior)
    )
    X["lvl_est"] = X["m_lt_mean"].fillna(fallback)
    X["lvl_recent"] = X["m_lt_mean_91"].fillna(X["m_lt_mean"]).fillna(fallback)
    # how far this meter sits from its peer group -- lets the model rescale
    X["m_vs_group"] = X["m_lt_mean"] - X["g_tanim_p6_guc"]
    X["m_vs_guc"] = X["m_lt_mean"] - X["g_guc"]

    # seasonal expectation: level + month deviation (meter's own, else group)
    X["seas_dev"] = (
        X["m_month_dev"].fillna(X["s_ilce"]).fillna(X["s_guc"]).fillna(X["s_global"]).fillna(0)
    )
    X["naive_log"] = X["lvl_est"] + X["seas_dev"]

    # --- weather response: measured coefficient x observed driver ----------
    # Walk the same hierarchy the level estimate uses, so a cold meter inherits
    # the cooling response of its substation prefix / district / rating class.
    # Assembled in one concat -- inserting these one at a time fragments a
    # 140-column frame and pandas rightly complains.
    derived = {}
    for name in DRIVERS:
        est = X[f"m_{name}_beta"]
        for keys in BETA_FALLBACK:
            est = est.fillna(X[f"g_{'_'.join(keys)}_{name}_beta"])
        est = est.fillna(0.0)
        derived[f"{name}_beta_est"] = est
        # absolute response -- informative in its own right, especially for
        # cold meters whose seas_dev is only a coarse group fallback
        derived[f"{name}_response"] = est * X[DRIVERS[name]]
        # departure-from-normal response -- the part `naive_log` cannot know
        derived[f"{name}_uplift"] = est * X[EXCESS[name]]
        derived[f"has_{name}_beta"] = X[f"m_{name}_beta"].notna().astype("int8")
    # Weather-aware naive: the level+season baseline, corrected for this year's
    # weather being hotter or colder than the 2015-2024 normal. Reported
    # alongside `naive_log` in train.py as the reference the model must beat.
    derived["naive_log_wx"] = (X["naive_log"] + derived["cdd_uplift"]
                               + derived["hdd_uplift"])
    X = pd.concat([X, pd.DataFrame(derived, index=X.index)], axis=1)

    for c in CAT_COLS:
        X[c] = X[c].astype("string").astype("category")
    return X


DROP = [ID, DATE, TARGET, "id", LOG, "cutoff"]

# Everything that came from outside the competition files. `is_holiday` is
# deliberately NOT listed: a holiday flag existed before external data was
# added, so leaving it in both arms keeps the A/B honest about what the
# external sources actually bought.
EXTERNAL_PREFIXES = ("w_", "c_")
EXTERNAL_MARKERS = ("_beta", "_uplift", "_response", "naive_log_wx")


def is_external(col):
    return (col.startswith(EXTERNAL_PREFIXES)
            or any(m in col for m in EXTERNAL_MARKERS))


def feature_columns(X, mode="all"):
    """mode='all' -> everything; mode='base' -> pre-external-data columns only.

    The 'base' arm reproduces the feature set as it stood before weather.py and
    calendar_tr.py existed, so `train.py --features base` measures the external
    data's contribution directly instead of by comparison with an old logfile.
    """
    cols = [c for c in X.columns if c not in DROP]
    if mode == "base":
        cols = [c for c in cols if not is_external(c)]
    elif mode != "all":
        raise ValueError(f"unknown feature mode {mode!r}")
    return cols
