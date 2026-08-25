"""Turkish working calendar, 2024-2026.

WHY A MODULE AND NOT A FLAG
    A boolean `is_holiday` cannot express the thing that actually moves load.
    Kurban Bayramı 2026 falls 27-30 May, but the government added Monday 25 May
    (full) and Tuesday 26 May (half, arefe) as public-sector administrative
    leave, so the real non-working block is **23-31 May 2026: nine consecutive
    days sitting inside the 122-day horizon**. Industry in Manisa (SALİHLİ,
    TURGUTLU, AKHİSAR, SOMA) shuts for a block like that; a one-day flag on
    four dates cannot represent it, and the model has no other way to find out.

    So this module derives block structure -- run length, position in run,
    distance to the nearest bayram -- rather than exposing a single indicator.

SOURCES  (reproduce in the notebook's credits section)
    Resmî Gazete / Cumhurbaşkanlığı Kabine announcements, as reported by:
      Ramazan 2025 9-day block (admin leave 2-4 Apr) - Hürriyet / NTV
      Kurban  2026 9-day block (admin leave 25 May full + 26 May half) - Hürriyet
    2026 fixed national days cross-checked against İş Bankası / CottGroup
    resmî tatil calendars.

PUBLIC VS PRIVATE
    Administrative leave binds the public sector; private employers keep the
    shorter statutory holiday. Both matter to a distribution transformer, so
    the two are kept as separate columns rather than merged -- the model can
    weight them differently per district.

LEAKAGE
    Pure function of the calendar date. No target, no cutoff, no meter.
    Same contract as weather.py; asserted by src/check_leakage.py.
"""
import numpy as np
import pandas as pd

# --- statutory holidays (resmî tatil), full days --------------------------
OFFICIAL = pd.to_datetime([
    # 2024 tail, for the weather/feature lead-in window
    "2024-10-29", "2024-12-31",
    # 2025
    "2025-01-01",                                              # Yılbaşı
    "2025-03-30", "2025-03-31", "2025-04-01",                  # Ramazan Bayramı
    "2025-04-23",                                              # Ulusal Egemenlik
    "2025-05-01",                                              # Emek ve Dayanışma
    "2025-05-19",                                              # Atatürk'ü Anma
    "2025-06-06", "2025-06-07", "2025-06-08", "2025-06-09",    # Kurban Bayramı
    "2025-07-15",                                              # Demokrasi Günü
    "2025-08-30",                                              # Zafer Bayramı
    "2025-10-29",                                              # Cumhuriyet Bayramı
    # 2026
    "2026-01-01",
    "2026-03-19", "2026-03-20", "2026-03-21",                  # Ramazan Bayramı
    "2026-04-23",
    "2026-05-01",
    "2026-05-19",
    "2026-05-27", "2026-05-28", "2026-05-29", "2026-05-30",    # Kurban Bayramı
    "2026-07-15",
    "2026-08-30",
    "2026-10-29",
])

# --- arefe: statutory half-days, afternoon off ----------------------------
ARIFE = pd.to_datetime([
    "2025-03-29", "2025-06-05",
    "2026-03-18", "2026-05-26",
])

# --- confirmed public-sector administrative leave (the "bridge") ----------
# Only dates with an actual announcement. Speculative bridges are deliberately
# NOT invented: a wrong bridge teaches the model a shutdown that never happened.
ADMIN_LEAVE = pd.to_datetime([
    # Ramazan 2025: block ran 29 Mar -> 6 Apr (9 days)
    "2025-04-02", "2025-04-03", "2025-04-04",
    # Kurban 2026: block runs 23 -> 31 May (9 days). IN THE HORIZON.
    "2026-05-25", "2026-05-26",
])

# Which holiday dates are religious (bayram) rather than national days.
# Bayram drives mass intercity travel -- load leaves the metro districts and
# shows up in the rural and coastal ones. National days do not do this.
BAYRAM = pd.to_datetime([
    "2025-03-30", "2025-03-31", "2025-04-01",
    "2025-06-06", "2025-06-07", "2025-06-08", "2025-06-09",
    "2026-03-19", "2026-03-20", "2026-03-21",
    "2026-05-27", "2026-05-28", "2026-05-29", "2026-05-30",
])

# --- school summer break (approximate, +/- a few days) --------------------
# MEB sets the exact last/first bell each year; the precise day matters far
# less than the regime change, which is a population shift toward ÇEŞME, URLA,
# SEFERİHİSAR, DİKİLİ and away from the metro districts.
SUMMER_BREAKS = [
    ("2025-06-21", "2025-09-07"),
    ("2026-06-20", "2026-09-06"),
]


def _nonwork_runs(idx, nonwork):
    """Contiguous-block length and 1-indexed position, per date.

    A "block" is any maximal run of consecutive non-working days -- weekends,
    statutory holidays and administrative leave all count, which is what makes
    a bayram that lands next to a weekend read as one long shutdown.
    """
    nw = pd.Series(nonwork.to_numpy(), index=idx)
    # new block whenever the previous day was a working day
    starts = (~nw.shift(1, fill_value=False)) & nw
    block_id = starts.cumsum().where(nw)
    run_len = block_id.map(block_id.value_counts()).fillna(0)
    pos = nw.groupby(block_id).cumsum().where(nw).fillna(0)
    return run_len.to_numpy(), pos.to_numpy()


def table(start="2024-11-01", end="2026-12-31"):
    """One row per calendar date with every derived calendar feature."""
    d = pd.date_range(start, end, freq="D")
    t = pd.DataFrame({"tarih": d})

    official = t["tarih"].isin(OFFICIAL)
    arife = t["tarih"].isin(ARIFE)
    admin = t["tarih"].isin(ADMIN_LEAVE)
    weekend = t["tarih"].dt.dayofweek >= 5

    t["c_is_holiday"] = official.astype("int8")
    t["c_is_arife"] = arife.astype("int8")
    t["c_is_admin_leave"] = admin.astype("int8")
    t["c_is_bayram"] = t["tarih"].isin(BAYRAM).astype("int8")

    # Statutory-only block (what private-sector load sees) and the extended
    # public-sector block. Arefe is a half day: it opens a block but is not
    # itself fully closed, so it counts as non-working for run purposes.
    nonwork_stat = official | arife | weekend
    nonwork_ext = nonwork_stat | admin

    run_s, pos_s = _nonwork_runs(t.index, nonwork_stat)
    run_e, pos_e = _nonwork_runs(t.index, nonwork_ext)
    t["c_run_len"] = run_s.astype("int8")
    t["c_run_pos"] = pos_s.astype("int8")
    t["c_run_len_ext"] = run_e.astype("int8")
    t["c_run_pos_ext"] = pos_e.astype("int8")
    # the single most expressive column: a 9-day shutdown vs a 2-day weekend
    t["c_is_long_break"] = (t["c_run_len_ext"] >= 4).astype("int8")

    # signed distance to the nearest bayram day, clipped -- the run-up and the
    # return are both visible in load, and they are not symmetric.
    if len(BAYRAM):
        bd = np.sort(BAYRAM.to_numpy().astype("datetime64[D]").astype("int64"))
        dd = t["tarih"].to_numpy().astype("datetime64[D]").astype("int64")
        j = np.searchsorted(bd, dd)
        prev_gap = np.where(j > 0, dd - bd[np.clip(j - 1, 0, len(bd) - 1)], 9999)
        next_gap = np.where(j < len(bd), bd[np.clip(j, 0, len(bd) - 1)] - dd, 9999)
        signed = np.where(prev_gap <= next_gap, -prev_gap, next_gap)
        t["c_days_to_bayram"] = np.clip(signed, -21, 21).astype("int8")
    else:
        t["c_days_to_bayram"] = np.int8(21)

    summer = pd.Series(False, index=t.index)
    for s, e in SUMMER_BREAKS:
        summer |= t["tarih"].between(pd.Timestamp(s), pd.Timestamp(e))
    t["c_school_break"] = summer.astype("int8")

    return t


_CACHE = None


def load():
    global _CACHE
    if _CACHE is None:
        _CACHE = table()
    return _CACHE


def columns():
    return [c for c in load().columns if c.startswith("c_")]


if __name__ == "__main__":
    t = load()
    print(f"calendar: {t.shape}  {t.tarih.min().date()} -> {t.tarih.max().date()}")
    print(f"features: {columns()}\n")
    print("Kurban Bayramı 2026 block (must read as 9 consecutive non-working days):")
    win = t[t.tarih.between("2026-05-21", "2026-06-02")].copy()
    win["gun"] = win.tarih.dt.day_name().str[:3]
    print(win[["tarih", "gun", "c_is_holiday", "c_is_arife", "c_is_admin_leave",
               "c_run_len_ext", "c_run_pos_ext", "c_is_long_break"]].to_string(index=False))
    print("\nLong breaks overlapping the 2026-04-01..07-31 horizon:")
    h = t[t.tarih.between("2026-04-01", "2026-07-31") & (t.c_is_long_break == 1)]
    for rl, grp in h.groupby("c_run_len_ext"):
        print(f"  run_len={rl}: {grp.tarih.dt.strftime('%m-%d').tolist()}")
