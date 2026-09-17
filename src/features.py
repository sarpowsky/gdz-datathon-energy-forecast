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
# Each driver is (absolute column, departure-from-normal column). `dry` is the
# root-zone water deficit: district regressions put the Aegean summer ramp on
# irrigation pumping rather than air conditioning (weather.py, AGRI_VARS), so
# the meter needs a measured response to soil dryness the same way it has one
# to degree-days. `w_smd` is pre-scaled in weather.py to CDD-like dispersion so
# BETA_SHRINK_LAMBDA and the clips below keep one meaning across all drivers.
DRIVERS = {"cdd": "w_cdd22", "hdd": "w_hdd18", "dry": "w_smd"}
EXCESS = {"cdd": "w_cdd_excess", "hdd": "w_hdd_excess", "dry": "w_smd_excess"}

# Shrinkage of the per-meter slope toward its group estimate, weighted by the
# driver variance mass `ss` actually observed for that meter:
#     w = ss / (ss + LAMBDA);  est = w * own_slope + (1 - w) * group_slope
# LAMBDA is in ss units (a meter with ss == LAMBDA keeps half its own slope).
# The clips keep near-degenerate fits from proposing physically absurd
# responses. Calibrated on the folds; see docs/EXTERNAL-DATA.md section 6.
BETA_SHRINK_LAMBDA = 30.0
BETA_RAW_CLIP = (-1.0, 2.0)
BETA_EST_CLIP = (-0.4, 0.8)


def _ols_components(df, keys, x, y):
    """Per-group OLS ingredients: n, ss (driver variance mass), raw slope."""
    d = df[list(keys) + [x, y]].dropna()
    d = d.assign(_xy=d[x] * d[y], _xx=d[x] * d[x])
    a = d.groupby(list(keys), observed=True).agg(
        n=(x, "size"), sx=(x, "sum"), sy=(y, "sum"),
        sxy=("_xy", "sum"), sxx=("_xx", "sum"),
    )
    cov = a["sxy"] - a["sx"] * a["sy"] / a["n"]
    a["ss"] = a["sxx"] - a["sx"] ** 2 / a["n"]
    a["slope"] = cov / a["ss"].replace(0, np.nan)
    return a[["n", "ss", "slope"]]


def _ols_slope(df, keys, x, y, min_n=45, min_var=0.5):
    """Closed-form OLS slope of y on x within each group.

    Returned as NaN where the group is too short or the driver barely varies
    (a meter whose history is all winter has no cooling response to measure).
    NaN is the signal for the hierarchical fallback in build().
    """
    a = _ols_components(df, keys, x, y)
    ok = (a["n"] >= min_n) & (a["ss"] / a["n"] >= min_var)
    return a["slope"].where(ok)


def weather_betas(hist, wx, prefix, keys=(ID,), min_n=45, components=False):
    """Per-group sensitivity of log consumption to cooling/heating degree-days.

    hist must already be restricted to <= cutoff by the caller.
    components=True additionally returns the ungated raw slope and its driver
    variance mass `ss` per driver -- the ingredients for shrinkage in build().
    """
    cols = list(dict.fromkeys(list(keys) + ["ilce", DATE, TARGET]))
    h = hist[[c for c in cols if c in hist.columns]].copy()
    h[LOG] = np.log1p(h[TARGET])
    h = h.merge(wx[["ilce", DATE] + list(DRIVERS.values())],
                on=["ilce", DATE], how="left")

    out = None
    for name, driver in DRIVERS.items():
        a = _ols_components(h, keys, driver, LOG)
        ok = (a["n"] >= min_n) & (a["ss"] / a["n"] >= 0.5)
        s = a["slope"].where(ok).rename(f"{prefix}_{name}_beta").to_frame()
        if components:
            s[f"{prefix}_{name}_slope_raw"] = a["slope"]
            s[f"{prefix}_{name}_ss"] = a["ss"]
        out = s if out is None else out.join(s, how="outer")
    return out.reset_index()


# --------------------------------------------------- hierarchy / cold start
# Nested (parent-anchored) empirical-Bayes shrinkage.
#
# The flat `g_*` tables below each shrink a group mean toward the GLOBAL prior.
# For a warm meter that is harmless -- `m_lt_mean` dominates anyway. For a cold
# meter it is the whole prediction, and it is measurably wrong: `tanim_p6`
# groups have a median of 3 meters, so k=10 pulls them ~77% of the way back to
# the global mean, and conditioning on p6 destroys the `guc` signal instead of
# refining it. Measured out-of-sample on genuinely-cold meters at five cutoffs,
# the shipped fallback chain explains R^2=0.040 of their log level; `guc` alone
# explains 0.138. The EDA's R^2=0.594 for p6+guc was in-sample on WARM meters
# with >=30 observations and does not transfer.
#
# The fix is to shrink each level toward its PARENT's estimate rather than the
# global mean, so a sparse p6 group falls back to its (ilce, guc) cell instead
# of to the grand mean. Same five cutoffs: R^2=0.151, and it wins on every one.
# k values sit on a broad plateau (see docs/EDA-FINDINGS.md), so they are not
# finely tuned.
NEST_LAYERS = [(("guc",), 10.0), (("ilce", "guc"), 40.0), (("tanim_p6",), 40.0)]

# Fit that prior on the meters that were still REPORTING at the cutoff.
#
# The prior's job is to guess the level of a meter that is about to be
# commissioned. It was being fitted over every meter that ever appears in
# history -- including the ones that went dark months ago. At the real cutoff
# 740 of 5,344 history meters (13.8%) have not reported for over 91 days, and
# their mean log level is 5.641 against 6.406 for the active fleet. They drag
# every group mean down, and a brand-new meter is by construction active.
#
# Measured out-of-sample on genuinely-cold meters at five cutoffs
# (2025-08-31 .. 2025-12-31), fitting the prior on active meters only:
#   cold-row RMSLE  1.9334 -> 1.9127   (wins at all five)
#   prior bias      +0.319 -> +0.092   (truth minus prior, log units)
# The threshold is a step, not a tuned knob: every cut from 3 to 91 days scores
# 1.913-1.914 and only "no filter at all" scores 1.933. 91 is chosen as the
# loosest cut that gets the whole gain, so it drops the least fleet possible.
#
# Set to None to disable -- `g_nested_active` then equals `g_nested` and the
# pre-2026-08-28 cold prior is reproduced exactly.
PRIOR_ACTIVE_DAYS = 91

# --- refinements that apply to the ACTIVE-FLEET prior only -----------------
#
# Both of these change `g_nested_active` and nothing else. That column is in
# DROP, so the model never sees it: training, the feature set and the
# leaderboard-calibrated round count are untouched and warm-row predictions
# stay bit-identical. Same class of change as PRIOR_ACTIVE_DAYS itself.
#
# 1. PRIOR_ACTIVE_ORDINAL_GUC -- `guc` is an ordered transformer rating
#    (50 .. 35800), not 41 unrelated buckets. The categorical layer shrinks each
#    rating toward the GLOBAL mean, so a sparse rating loses the ordering
#    entirely and an unseen one (test has exactly one, 30930) contributes 0.
#    Replacing that layer with a fit linear in log1p(guc) keeps the axis.
#
# 2. PRIOR_ACTIVE_EXTRA_LAYERS -- `tanim_len` appended AFTER `tanim_p6`. The p6
#    groups hold a median of 3 meters and are shrunk hard, so a coarser
#    grouping still finds signal in the residual they leave.
#
# Measured model-free on genuinely-cold meters at the same five cutoffs
# (mean cold-row RMSLE, seasonal term included):
#   shipped                              1.9136   cold R^2 0.166
#   + ordinal guc                        1.9086   (-0.0050, wins 4/5)
#   + tanim_len                          1.9075   (-0.0061, wins 4/5)
#   + BOTH                               1.9036   (-0.0100, wins 5/5, R^2 0.174)
# Board estimate -0.0039 on the 22.2% cold-row share.
#
# Rejected in the same sweep, and worth recording because it was the standing
# hypothesis: commissioning-BATCH membership. A big-batch flag scores +0.0103
# and a batch-size bin +0.0207, each winning 0 of 5 cutoffs -- it does not
# merely fail to transfer, it actively hurts. Nothing else in (ilce, prefix,
# tanim_len, lok_depth, commissioning date, batch) moves cold R^2 past ~0.17.
# That is a statement about the columns, NOT about irreducibility: an oracle
# given each cold meter's own true mean level scores 0.348 against this
# prior's 1.914, i.e. 96.7% of cold SQUARED error is level error that no
# column we hold reaches. See docs/LEDGER.md, "What #8 prices".
#
# Set both back to False / [] to reproduce the ledger #6 prior exactly.
PRIOR_ACTIVE_ORDINAL_GUC = False
PRIOR_ACTIVE_EXTRA_LAYERS = []          # measured: [(("tanim_len",), 40.0)]


def _ordinal_guc_layer(per_meter, prior, all_guc=None):
    """First nested layer from a fit linear in log1p(guc), as a lookup table.

    Returned in the same (keys, adj) shape the shrunk layers use, so
    `apply_nested` consumes it unchanged. Valid only as the FIRST layer, where
    the parent estimate is the constant `prior` -- fitting `lvl` directly and
    subtracting `prior` is then exactly fitting the residual.

    `all_guc` should be every rating in train u test, so a rating unseen in
    history still lands on the ordered axis instead of contributing 0 and
    dropping the meter to the global prior.
    """
    x = np.log1p(per_meter["guc"].to_numpy(dtype=float))
    b = np.polyfit(x, per_meter["lvl"].to_numpy(dtype=float), 1)
    gucs = np.unique(per_meter["guc"].to_numpy() if all_guc is None
                     else np.asarray(all_guc))
    adj = pd.DataFrame({"guc": gucs,
                        "_adj": np.polyval(b, np.log1p(gucs.astype(float))) - float(prior)})
    return ["guc"], adj


def nested_prior(per_meter, prior, layers=None, ordinal_guc=False, all_guc=None):
    """Fit the nested hierarchy; return [(keys, adjustment_table), ...].

    Each layer regresses the residual left by its parent onto its own grouping
    and shrinks that residual by n/(n+k). Applying the layers in order and
    summing reconstructs the level estimate. `per_meter` must be built from
    history only, so this inherits the cutoff guarantee of its caller.
    """
    # Resolved at call time, not bound as a default: NEST_LAYERS is the
    # documented rollback switch and a default argument would freeze it at
    # import, silently ignoring anyone who sets it.
    layers = NEST_LAYERS if layers is None else layers
    fitted = np.full(len(per_meter), float(prior))
    tables = []
    for keys, k in layers:
        keys = list(keys)
        if ordinal_guc and not tables and keys == ["guc"]:
            # only ever as the first layer -- see _ordinal_guc_layer
            keys, adj = _ordinal_guc_layer(per_meter, prior, all_guc)
        else:
            g = (per_meter.assign(_r=per_meter["lvl"].to_numpy() - fitted)
                 .groupby(keys, observed=True)["_r"].agg(["mean", "size"]))
            adj = (g["mean"] * g["size"] / (g["size"] + k)).rename("_adj").reset_index()
        fitted = fitted + (per_meter[keys].merge(adj, on=keys, how="left")["_adj"]
                           .fillna(0.0).to_numpy())
        tables.append((keys, adj))
    return tables


def apply_nested(X, tables, prior):
    """Sum the fitted layer adjustments onto the global prior for each row.

    With NEST_LAYERS empty this returns all-NaN rather than a constant, so the
    flat fallback chain in build() takes over and the pre-nested behaviour is
    reproduced exactly. That is the rollback path if the leaderboard disagrees
    with the folds -- setting NEST_LAYERS = [] is enough, no code change.
    """
    if not tables:
        return np.full(len(X), np.nan)
    est = np.full(len(X), float(prior))
    for keys, adj in tables:
        est = est + (X[keys].merge(adj, on=keys, how="left")["_adj"]
                     .fillna(0.0).to_numpy())
    return est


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

    # Unsmoothed sibling statistics at the two strongest prefix levels. The
    # k=10 smoothing above pulls a 3-meter prefix group most of the way to the
    # global prior -- erasing exactly the signal a cold meter needs (EDA: 93.3%
    # of cold meters share a p6 prefix; p6+guc explains R^2=0.59 of log level).
    # Median resists one giant sibling; std says how trustworthy the group
    # prior is; the mean log rating lets the model rescale a meter that is
    # rated far above or below its siblings.
    per_meter["lguc"] = np.log1p(per_meter["guc"])
    for keys in (("tanim_p6",), ("tanim_p5",)):
        name = "g_" + "_".join(keys)
        sib = per_meter.groupby(list(keys), observed=True).agg(
            **{f"{name}_med": ("lvl", "median"),
               f"{name}_std": ("lvl", "std"),
               f"{name}_lguc": ("lguc", "mean")}).reset_index()
        tables[keys] = tables[keys].merge(sib, on=list(keys), how="left")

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
    nest = nested_prior(per_meter, prior)

    # Second copy of the same prior, fitted only on meters still reporting at
    # the cutoff. Used by the cold-row prior in train.py; deliberately NOT a
    # model feature (see DROP), so training is untouched and this stacks on the
    # leaderboard-calibrated recipe as pure post-processing.
    if PRIOR_ACTIVE_DAYS is None:
        return tables, seas, glob, prior, nest, (nest, prior)
    last = h.groupby(ID, observed=True)[DATE].max()
    stale = (cutoff - per_meter[ID].map(last)).dt.days
    act = per_meter[stale <= PRIOR_ACTIVE_DAYS].reset_index(drop=True)
    if act.empty:
        return tables, seas, glob, prior, nest, (nest, prior)
    prior_a = act["lvl"].mean()
    # The refinements below touch this fit ONLY -- `nest` above (the model
    # feature `g_nested`) is deliberately left alone, which is what keeps warm
    # rows bit-identical. See PRIOR_ACTIVE_ORDINAL_GUC.
    nest_a = nested_prior(act, prior_a,
                          layers=list(NEST_LAYERS) + list(PRIOR_ACTIVE_EXTRA_LAYERS),
                          ordinal_guc=PRIOR_ACTIVE_ORDINAL_GUC,
                          all_guc=meta["guc"].dropna().unique())
    return tables, seas, glob, prior, nest, (nest_a, prior_a)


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
            "-- features would leak the target (see docs/MODELING-PLAN.md)"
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
    tables, seas, glob, prior, nest, nest_act = group_features(hist, meta, cutoff)
    mbeta = weather_betas(hist, wx, "m", keys=(ID,), components=True)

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
    # rating offset from the p6 siblings: a meter rated 4x its group's typical
    # transformer should not inherit the group level unadjusted
    X["d_lguc_p6"] = X["log_guc"] - X["g_tanim_p6_lguc"]

    # Parent-anchored hierarchy estimate. Defined for every row -- each layer
    # contributes 0 where the group is unseen -- so it needs no fallback chain
    # of its own, and it is what a cold meter's prediction now rests on.
    X["g_nested"] = apply_nested(X, nest, prior)
    # Same estimate, active fleet only. Cold rows are routed onto this by
    # train.cold_prior_log; it is dropped before the model sees the matrix.
    X["g_nested_active"] = apply_nested(X, nest_act[0], nest_act[1])

    # Best available level estimate. The nested estimate leads; the old flat
    # chain stays behind it purely as a backstop, since `g_nested` is never NaN.
    fallback = (
        X["g_nested"]
        .fillna(X["g_tanim_p6_guc"])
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
        group_est = X[f"m_{name}_beta"] * np.nan  # start all-NaN, walk the chain
        for keys in BETA_FALLBACK:
            group_est = group_est.fillna(X[f"g_{'_'.join(keys)}_{name}_beta"])
        group_est = group_est.fillna(0.0)
        # Precision-weighted shrinkage instead of the old hard gate: a meter
        # with any measured driver variance keeps a share of its OWN slope
        # proportional to that variance mass, the rest coming from its group.
        # The old gate (min_n=45, min_var=0.5) left 47% of meters on the pure
        # group estimate, which attenuates the summer ramp they must climb.
        raw = X[f"m_{name}_slope_raw"].clip(*BETA_RAW_CLIP)
        w = X[f"m_{name}_ss"] / (X[f"m_{name}_ss"] + BETA_SHRINK_LAMBDA)
        est = (w * raw + (1 - w) * group_est).where(raw.notna(), group_est)
        est = est.clip(*BETA_EST_CLIP)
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
    # the shrinkage ingredients are consumed above, not model features
    X = X.drop(columns=[f"m_{n}_{s}" for n in DRIVERS for s in ("slope_raw", "ss")])
    X = pd.concat([X, pd.DataFrame(derived, index=X.index)], axis=1)

    for c in CAT_COLS:
        X[c] = X[c].astype("string").astype("category")
    return X


# `g_nested_active` is post-processing input, not a feature: keeping it out of
# the matrix is what makes the active-fleet prior stack on the calibrated recipe
# without retraining. See PRIOR_ACTIVE_DAYS.
DROP = [ID, DATE, TARGET, "id", LOG, "cutoff", "g_nested_active"]

# Everything that came from outside the competition files. `is_holiday` is
# deliberately NOT listed: a holiday flag existed before external data was
# added, so leaving it in both arms keeps the A/B honest about what the
# external sources actually bought.
EXTERNAL_PREFIXES = ("w_", "c_")
EXTERNAL_MARKERS = ("_beta", "_uplift", "_response", "naive_log_wx")

# The agronomic block added on 2026-08-27 (root-zone moisture, ET0, water
# deficit, VPD, sunshine) and the `dry` response it enables. Split out so
# `--features noagri` can measure what it bought on its own, rather than
# lumping it in with the thermal weather that was already there.
# "w_sm" deliberately covers w_sm, w_smd, w_smd_excess and w_sm_anom in one
# prefix. Listing the derived names individually let the RAW column w_sm slip
# through the control arm, which is how a "no agronomy" baseline ended up with
# 153 features instead of 152 and failed to reproduce the pre-agronomy result.
AGRI_PREFIXES = ("w_et0", "w_vpd", "w_sun", "w_sm", "w_wdef", "w_dry_run")
AGRI_MARKERS = ("dry_beta", "dry_response", "dry_uplift", "_dry_beta")
# The bulk atmospheric-demand covariates, as distinct from the root-zone
# dryness the per-meter response is actually fitted on. `--features agrilite`
# keeps the response chain and drops these, to test whether the block earns
# its width or merely dilutes feature_fraction.
AGRI_BULK_PREFIXES = ("w_et0", "w_vpd", "w_sun", "w_wdef", "w_dry_run")


def is_agri(col):
    return col.startswith(AGRI_PREFIXES) or any(m in col for m in AGRI_MARKERS)


def is_agri_bulk(col):
    return col.startswith(AGRI_BULK_PREFIXES)


def is_external(col):
    return (col.startswith(EXTERNAL_PREFIXES)
            or any(m in col for m in EXTERNAL_MARKERS))


def feature_columns(X, mode="all"):
    """mode='all' | 'base' (no external at all) | 'noagri' (external, no agronomy).

    The 'base' arm reproduces the feature set as it stood before weather.py and
    calendar_tr.py existed, so `train.py --features base` measures the external
    data's contribution directly instead of by comparison with an old logfile.
    """
    cols = [c for c in X.columns if c not in DROP]
    if mode == "base":
        cols = [c for c in cols if not is_external(c)]
    elif mode == "noagri":
        cols = [c for c in cols if not is_agri(c)]
    elif mode == "agrilite":
        cols = [c for c in cols if not is_agri_bulk(c)]
    elif mode != "all":
        raise ValueError(f"unknown feature mode {mode!r}")
    return cols
