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

from config import DATE, ID, TARGET

LOG = "lt"  # log1p(target)

# Turkish religious holidays (moving) + fixed national days, 2025-2026.
HOLIDAYS = pd.to_datetime([
    # 2025
    "2025-01-01", "2025-03-30", "2025-03-31", "2025-04-01",  # Ramazan Bayramı
    "2025-04-23", "2025-05-01", "2025-05-19", "2025-06-06", "2025-06-07",
    "2025-06-08", "2025-06-09",  # Kurban Bayramı
    "2025-07-15", "2025-08-30", "2025-10-29",
    # 2026
    "2026-01-01", "2026-03-19", "2026-03-20", "2026-03-21",  # Ramazan Bayramı
    "2026-04-23", "2026-05-01", "2026-05-19",
    "2026-05-27", "2026-05-28", "2026-05-29", "2026-05-30",  # Kurban Bayramı
    "2026-07-15", "2026-08-30", "2026-10-29",
])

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
def add_calendar(df, cutoff):
    d = df[DATE]
    df["month"] = d.dt.month.astype("int8")
    df["day"] = d.dt.day.astype("int8")
    df["dow"] = d.dt.dayofweek.astype("int8")
    df["doy"] = d.dt.dayofyear.astype("int16")
    df["week"] = d.dt.isocalendar().week.astype("int16")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["is_holiday"] = d.isin(HOLIDAYS).astype("int8")
    df["days_ahead"] = (d - pd.Timestamp(cutoff)).dt.days.astype("int16")
    # smooth annual seasonality
    ang = 2 * np.pi * df["doy"] / 365.25
    df["doy_sin"], df["doy_cos"] = np.sin(ang), np.cos(ang)
    angw = 2 * np.pi * df["dow"] / 7.0
    df["dow_sin"], df["dow_cos"] = np.sin(angw), np.cos(angw)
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


def build(hist, frame, cutoff, meta=None):
    """Assemble the full design matrix for `frame`."""
    cutoff = pd.Timestamp(cutoff)
    if meta is None:
        # metadata is static per meter and identical in train/test -- safe to
        # take from both frames.
        meta = (
            pd.concat([hist[META_COLS], frame[META_COLS]])
            .drop_duplicates(subset=[ID])
            .reset_index(drop=True)
        )

    mf, month_prof, dow_prof = meter_features(hist, cutoff)
    tables, seas, glob, prior = group_features(hist, meta, cutoff)

    X = frame.copy()
    X = add_calendar(X, cutoff)
    X = X.merge(mf, on=ID, how="left")
    X = X.merge(month_prof, on=[ID, "month"], how="left")
    X = X.merge(dow_prof, on=[ID, "dow"], how="left")

    for keys, tbl in tables.items():
        X = X.merge(tbl, on=list(keys), how="left")
    for keys, tbl in seas.items():
        X = X.merge(tbl, on=list(keys) + ["month"], how="left")
    X = X.merge(glob, on="month", how="left")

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

    for c in CAT_COLS:
        X[c] = X[c].astype("string").astype("category")
    return X


DROP = [ID, DATE, TARGET, "id", LOG, "cutoff"]


def feature_columns(X):
    return [c for c in X.columns if c not in DROP]
