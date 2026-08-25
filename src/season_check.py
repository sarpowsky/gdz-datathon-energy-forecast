"""Check a submission's summer ramp against a WEATHER-ADJUSTED expectation.

CV cannot cover Apr-Jul (see config.VALID_FOLDS), so this is the last line of
defence against a flattened summer ramp. Run it before every upload.

WHY THIS WAS REWRITTEN
    The original version compared the predicted 2026 monthly means against the
    2025 actuals and warned if the Jul/May ratio came out low. With weather
    data available that comparison is now known to be biased, in a way that
    would have caused a real mistake:

        District-mean July temperature   2025: 30.04C    2026: 27.51C
        District-mean July CDD22         2025:  8.04     2026:  5.54  (-31%)
        Apr-Jul anomaly vs 2015-24 normal 2025: +0.53C   2026: -0.77C

    Summer 2026 was materially cooler than summer 2025. A model that predicted
    the same ramp as 2025 would be WRONG, and the old check would have passed
    it while flagging the correct answer as a failure. So the expectation is
    now scaled by the observed degree-day difference between the two years.

THREE FIXES OVER THE ORIGINAL
    1. Compare in log space. RMSLE scores log error, and a raw-scale mean over
       a five-orders-of-magnitude target is dominated by a handful of giant
       meters -- it moves with the tail, not with the ramp.
    2. Control the meter population. 2,024 test meters are commissioned
       mid-window; their absence from April and presence in July drags the
       monthly means around for reasons that have nothing to do with season.
    3. Adjust for weather, as above.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D
import features as F
import weather as W
from config import DATE, ID, TARGET, TRAIN_END

REF_START, REF_END = "2025-04-01", "2025-07-31"


def _log_profile(df, col):
    """Mean log1p by month -- the quantity RMSLE actually cares about."""
    return df.groupby(df[DATE].dt.month)[col].apply(lambda s: float(np.log1p(s).mean()))


def _stable_meters(df):
    """Meters observed in all four months, so the profile is not a mix effect."""
    n = df.groupby(ID)[DATE].apply(lambda s: s.dt.month.nunique())
    return set(n[n == 4].index)


def main(path):
    sub = pd.read_csv(path, dtype={"id": "string"})
    te = D.load_test()
    tr = D.load_train()
    te = te.copy()
    te["pred"] = te["id"].map(dict(zip(sub["id"], sub[TARGET])))
    if te["pred"].isna().any():
        print(f"WARNING: {te['pred'].isna().sum():,} test rows unmatched in submission")

    # --- population-controlled log profiles --------------------------------
    warm = set(tr[ID].unique())
    P = te[te[ID].isin(_stable_meters(te) & warm)]
    ref = tr[tr[DATE].between(REF_START, REF_END)]
    A = ref[ref[ID].isin(_stable_meters(ref))]

    lp, la = _log_profile(P, "pred"), _log_profile(A, TARGET)

    # --- weather adjustment ------------------------------------------------
    wx = W.load()
    wx = wx.assign(y=wx[DATE].dt.year, m=wx[DATE].dt.month)
    s = wx[wx["m"].between(4, 7)]
    cdd = s.groupby(["y", "m"])["w_cdd22"].mean().unstack(0)

    # Typical cooling sensitivity actually fitted at the real cutoff, so the
    # adjustment uses this model's own coefficient rather than a guess.
    cut = pd.Timestamp(TRAIN_END)
    beta = F.weather_betas(tr[tr[DATE] <= cut], wx, "m", keys=(ID,))
    b = float(beta["m_cdd_beta"].median())

    print(f"Reference: Apr-Jul 2025 actuals, {len(_stable_meters(ref)):,} meters "
          f"present all 4 months")
    print(f"Predicted: {len(_stable_meters(te) & warm):,} warm test meters "
          f"present all 4 months")
    print(f"Median fitted cooling beta at {cut.date()}: {b:.4f} log-kWh per CDD\n")

    rows = []
    for m in (4, 5, 6, 7):
        d_cdd = cdd.loc[m, 2026] - cdd.loc[m, 2025]
        rows.append({
            "month": m,
            "cdd_2025": cdd.loc[m, 2025],
            "cdd_2026": cdd.loc[m, 2026],
            "d_cdd": d_cdd,
            "log_actual_2025": la[m],
            "log_expected_2026": la[m] + b * d_cdd,
            "log_pred_2026": lp[m],
        })
    t = pd.DataFrame(rows).set_index("month")
    t["gap"] = t["log_pred_2026"] - t["log_expected_2026"]
    print(t.round(3).to_string())

    # --- the ramp, which is what actually matters --------------------------
    ramp_a = la[7] - la[5]
    ramp_e = t.loc[7, "log_expected_2026"] - t.loc[5, "log_expected_2026"]
    ramp_p = lp[7] - lp[5]
    print(f"\nJul-May ramp in log space")
    print(f"  2025 actual                : {ramp_a:+.3f}  (x{np.exp(ramp_a):.2f})")
    print(f"  2026 expected (weather-adj): {ramp_e:+.3f}  (x{np.exp(ramp_e):.2f})")
    print(f"  2026 predicted             : {ramp_p:+.3f}  (x{np.exp(ramp_p):.2f})")
    print(f"  shortfall vs expectation   : {ramp_p - ramp_e:+.3f} log units")
    print(f"  (of the {ramp_a - ramp_p:+.3f} gap against raw 2025, "
          f"{ramp_a - ramp_e:+.3f} is explained by 2026 being cooler)")

    short = ramp_e - ramp_p
    if short > 0.15:
        print("\nWARNING: summer ramp is flattened beyond what the cooler 2026 "
              "weather explains. July will be under-predicted.")
    elif short > 0.05:
        print("\nNOTE: mild under-ramp, within the range weather noise can explain.")
    else:
        print("\nRamp is consistent with observed 2026 weather.")


if __name__ == "__main__":
    main(sys.argv[1])
