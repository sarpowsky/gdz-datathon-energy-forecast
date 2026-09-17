"""Q10b: do the guc-ordinal (Q7) and tanim_len (Q10) gains stack, and does
layer ORDER matter? tanim_len is coarser than tanim_p6, so it should sit above."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import harness as H
from config import DATE, ID

meta = H.meta_table()
REST_DEFAULT = [(("ilce", "guc"), 40.0), (("tanim_p6",), 40.0)]


def linfit(pm, X, prior):
    x = np.log1p(pm["guc"].to_numpy(float))
    b = np.polyfit(x, pm["lvl"].to_numpy(), 1)
    return np.polyval(b, x), np.polyval(b, np.log1p(X["guc"].to_numpy(float)))


def catfit(k):
    def f(pm, X, prior):
        g = (pm.assign(_r=pm["lvl"] - prior).groupby("guc", observed=True)["_r"]
             .agg(["mean", "size"]))
        adj = (g["mean"] * g["size"] / (g["size"] + k)).rename("_adj").reset_index()
        return (prior + pm[["guc"]].merge(adj, on="guc", how="left")["_adj"].fillna(0).to_numpy(),
                prior + X[["guc"]].merge(adj, on="guc", how="left")["_adj"].fillna(0).to_numpy())
    return f


def run(pm, X, first, rest):
    prior = float(pm["lvl"].mean())
    f_pm, f_X = first(pm, X, prior)
    fitted, est = f_pm.copy(), f_X.copy()
    for keys, k in rest:
        keys = list(keys)
        g = (pm.assign(_r=pm["lvl"].to_numpy() - fitted)
             .groupby(keys, observed=True)["_r"].agg(["mean", "size"]))
        adj = (g["mean"] * g["size"] / (g["size"] + k)).rename("_adj").reset_index()
        fitted = fitted + pm[keys].merge(adj, on=keys, how="left")["_adj"].fillna(0).to_numpy()
        est = est + X[keys].merge(adj, on=keys, how="left")["_adj"].fillna(0).to_numpy()
    return est


L = ("tlen",)
VAR = {
    "shipped":                       (catfit(10.), REST_DEFAULT),
    "ordinal guc only":              (linfit,      REST_DEFAULT),
    "tanim_len LAST only":           (catfit(10.), REST_DEFAULT + [(L, 40.)]),
    "tanim_len FIRST-ish only":      (catfit(10.), [(L, 40.)] + REST_DEFAULT),
    "ordinal + len LAST":            (linfit,      REST_DEFAULT + [(L, 40.)]),
    "ordinal + len FIRST-ish":       (linfit,      [(L, 40.)] + REST_DEFAULT),
}
rows = []
for c in H.CUTOFFS:
    hist, win, cold = H.split(c)
    pm = H.per_meter(hist, meta).query("stale <= 91").reset_index(drop=True)
    pm["tlen"] = pm["tanim_len"].astype(str)
    cd = cold.copy(); cd["tlen"] = cd["tanim_len"].astype(str)
    s = H.seasonal_index(hist, meta, ("ilce",))
    sd = (cd.assign(month=cd[DATE].dt.month)
          .merge(s, on=["ilce", "month"], how="left")["_s"].fillna(0).to_numpy())
    y = cd[H.LOG].to_numpy()
    for name, (first, rest) in VAR.items():
        est = run(pm, cd, first, rest)
        bym = pd.Series(est, index=cd[ID].to_numpy()).groupby(level=0).first()
        rows.append(dict(cutoff=c, var=name, rmsle=H.rmsle_log(y, est + sd),
                         r2=H.r2_meter(cd, bym)))
t = pd.DataFrame(rows)
p = t.pivot_table(index="var", columns="cutoff", values="rmsle")
ctl = p.loc["shipped"]
p["mean"] = p[H.CUTOFFS].mean(axis=1)
p["r2"] = t.pivot_table(index="var", columns="cutoff", values="r2")[H.CUTOFFS].mean(axis=1)
p["delta"] = p["mean"] - p.loc["shipped", "mean"]
p["wins"] = [(p.loc[i, H.CUTOFFS].to_numpy() < ctl[H.CUTOFFS].to_numpy()).sum() for i in p.index]
print("=== stacking the two small cold-prior winners ===")
print(p.sort_values("delta").round(4).to_string())

# board sizing
print("\n=== implied leaderboard move (cold rows are 22.2% of test) ===")
tot = 714688 * 1.04236 ** 2
for v in p.index:
    dc = p.loc[v, "mean"] - p.loc["shipped", "mean"]
    cold_now = 1.8415
    sse_d = 158369 * ((cold_now + dc) ** 2 - cold_now ** 2)
    print(f"  {v:26s} cold {cold_now:.4f}->{cold_now+dc:.4f}  "
          f"board {np.sqrt((tot+sse_d)/714688):.5f} ({np.sqrt((tot+sse_d)/714688)-1.04236:+.5f})")
