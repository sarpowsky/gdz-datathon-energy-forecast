"""Q10: what is left in the cold prior that we have not used?

Each candidate is appended as an extra nested layer on the shipped chain and
measured out-of-sample on genuinely-cold meters at the five cutoffs. Only
attributes a meter with NO history actually has are eligible: static metadata,
and its first-appearance date (a property of the row set, never of tuketim).
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import harness as H, data as D
from config import DATE, ID

SHIP = [(("guc",), 10.0), (("ilce", "guc"), 40.0), (("tanim_p6",), 40.0)]
meta = H.meta_table()
tr, te = H.train(), D.load_test()
first_all = (pd.concat([tr[[ID, DATE]], te[[ID, DATE]]])
             .groupby(ID, observed=True)[DATE].min())
bcount = first_all.value_counts()


def add_attrs(d):
    f = d[ID].map(first_all)
    d = d.copy()
    d["batch_n"] = f.map(bcount).astype(float)
    d["comm_dow"] = f.dt.dayofweek.astype(str)
    d["comm_month"] = f.dt.month.astype(str)
    d["big_batch"] = np.where(d["batch_n"] >= 50, "big", "small")
    d["batch_bin"] = pd.cut(d["batch_n"], [0, 1, 5, 20, 50, 200, 10 ** 6],
                            labels=["1", "2-5", "6-20", "21-50", "51-200", "200+"]).astype(str)
    d["tlen"] = d["tanim_len"].astype(str)
    d["ldep"] = d["lok_depth"].astype(str)
    d["ilce_p4"] = d["ilce"].astype(str) + "|" + d["tanim_p4"].astype(str)
    d["guc_batch"] = d["guc"].astype(str) + "|" + d["big_batch"]
    return d


CANDS = {
    "shipped chain (control)": [],
    "+ tanim_len":             [(("tlen",), 40.0)],
    "+ lok_depth":             [(("ldep",), 40.0)],
    "+ commissioning month":   [(("comm_month",), 40.0)],
    "+ commissioning dow":     [(("comm_dow",), 40.0)],
    "+ big-batch flag (>=50)": [(("big_batch",), 40.0)],
    "+ batch-size bin":        [(("batch_bin",), 40.0)],
    "+ guc x big-batch":       [(("guc_batch",), 40.0)],
    "+ ilce x tanim_p4":       [(("ilce_p4",), 40.0)],
    "+ tanim_p5":              [(("tanim_p5",), 40.0)],
    "+ ilce (plain)":          [(("ilce",), 40.0)],
    "+ ilce then tanim_p5":    [(("ilce",), 40.0), (("tanim_p5",), 40.0)],
}

rows = []
for c in H.CUTOFFS:
    hist, win, cold = H.split(c)
    pm = add_attrs(H.per_meter(hist, meta).query("stale <= 91").reset_index(drop=True))
    cd = add_attrs(cold)
    s = H.seasonal_index(hist, meta, ("ilce",))
    sd = (cd.assign(month=cd[DATE].dt.month)
          .merge(s, on=["ilce", "month"], how="left")["_s"].fillna(0).to_numpy())
    y = cd[H.LOG].to_numpy()
    for name, extra in CANDS.items():
        tables, prior = H.fit_nested(pm, SHIP + extra)
        est = H.apply_nested(cd, tables, prior)
        bym = pd.Series(est, index=cd[ID].to_numpy()).groupby(level=0).first()
        rows.append(dict(cutoff=c, cand=name, rmsle=H.rmsle_log(y, est + sd),
                         r2=H.r2_meter(cd, bym)))

t = pd.DataFrame(rows)
p = t.pivot_table(index="cand", columns="cutoff", values="rmsle")
ctl = p.loc["shipped chain (control)"]
p["mean"] = p[H.CUTOFFS].mean(axis=1)
p["r2"] = t.pivot_table(index="cand", columns="cutoff", values="r2")[H.CUTOFFS].mean(axis=1)
p["delta"] = p["mean"] - p.loc["shipped chain (control)", "mean"]
p["wins"] = [(p.loc[i, H.CUTOFFS].to_numpy() < ctl[H.CUTOFFS].to_numpy()).sum()
             for i in p.index]
print("=== extra nested layers on the cold prior, five cutoffs ===")
print(p.sort_values("delta").round(4).to_string())
print("\nwins = cutoffs (of 5) where the candidate beats the control")
