"""Q17: is `tanim` an ORDINAL asset ID with usable locality the p6 truncation misses?

Every cold-prior layer to date treats `tanim` categorically (p5/p6/p7 truncation).
#8 established that treating an ORDERED variable categorically destroys the axis
(`guc`: 41 buckets -> a fit linear in log1p(guc), -0.0050 cold RMSLE, 4/5).
That lesson was never applied to `tanim` itself, which is a numeric asset ID.

Layer under test: after the shipped active-fleet nested prior, estimate a meter's
remaining residual from its K nearest ACTIVE meters in numeric ID space, within
the same ID-length namespace, shrunk by n/(n+k).

Everything is fitted on history only and scored out-of-sample on genuinely cold
meters at the same five cutoffs the shipped refinements were measured on.
"""
import sys
sys.path.insert(0, "/home/sarpowsky/Development/Projects/GDZ-DATATHON/src")
import numpy as np, pandas as pd
import data as D, features as F, metrics as M, train as T
from config import DATE, TARGET, ID
LOG = F.LOG

CUTS = ["2025-08-31", "2025-09-30", "2025-10-31", "2025-11-30", "2025-12-31"]
GRID = [(K, k) for K in (5, 10, 20, 40) for k in (10.0, 40.0)]

tr = D.load_train()
first = tr.groupby(ID, observed=True)[DATE].min()
meta = D.meter_meta(tr) if hasattr(D, "meter_meta") else None


def numeric(s):
    v = pd.to_numeric(s.where(s.str.fullmatch(r"\d+")), errors="coerce")
    return v.to_numpy(dtype="float64")


def knn_resid(act_v, act_L, resid, tgt_v, tgt_L, K, k):
    """Shrunk mean residual of the K nearest active IDs in the same namespace."""
    out = np.zeros(len(tgt_v)); cov = np.zeros(len(tgt_v), dtype=bool)
    for L in np.unique(act_L[~np.isnan(act_L)]):
        am = (act_L == L) & ~np.isnan(act_v)
        tm = (tgt_L == L) & ~np.isnan(tgt_v)
        if am.sum() < 2 or tm.sum() == 0:
            continue
        av = act_v[am]; ar = resid[am]
        o = np.argsort(av); av = av[o]; ar = ar[o]
        cs = np.concatenate([[0.0], np.cumsum(ar)])
        idx = np.searchsorted(av, tgt_v[tm])
        # K nearest by value == a window of K around the insertion point;
        # take the best contiguous window of width K containing it.
        lo = np.clip(idx - K // 2, 0, max(len(av) - K, 0))
        hi = np.minimum(lo + K, len(av))
        n = hi - lo
        mean = (cs[hi] - cs[lo]) / np.maximum(n, 1)
        out[tm] = mean * n / (n + k)
        cov[tm] = n > 0
    return out, cov


rows = []
for cs in CUTS:
    cut = pd.Timestamp(cs)
    end = cut + pd.Timedelta(days=122)
    hist = tr[tr[DATE] <= cut]
    val = tr[(tr[DATE] > cut) & (tr[DATE] <= end)]
    cold_m = set(first[first > cut].index)
    v = val[val.tanim.isin(cold_m)].copy()
    if not len(v):
        continue
    v["l"] = np.log1p(v[TARGET].clip(lower=0))
    X = F.build(hist, v, cut)
    y = v[TARGET].to_numpy()
    base_log = T.cold_prior_log(X, 1.0)

    # --- refit the shipped active-fleet prior so we can read its residual ---
    h = hist.copy(); h[LOG] = np.log1p(h[TARGET])
    mcols = [c for c in F.META_COLS if c in hist.columns]
    per = h.groupby(ID, observed=True)[LOG].mean().rename("lvl").reset_index()
    per = per.merge(hist[mcols].drop_duplicates(subset=[ID]), on=ID, how="left")
    last = h.groupby(ID, observed=True)[DATE].max()
    stale = (cut - per[ID].map(last)).dt.days
    act = per[stale <= F.PRIOR_ACTIVE_DAYS].reset_index(drop=True)
    prior_a = act["lvl"].mean()
    tables = F.nested_prior(act, prior_a,
                            layers=list(F.NEST_LAYERS) + list(F.PRIOR_ACTIVE_EXTRA_LAYERS),
                            ordinal_guc=F.PRIOR_ACTIVE_ORDINAL_GUC,
                            all_guc=per["guc"].dropna().unique())
    fitted = F.apply_nested(act, tables, prior_a)
    resid = act["lvl"].to_numpy() - fitted
    act_v = numeric(act[ID].astype(str)); act_L = act[ID].astype(str).str.len().to_numpy(float)

    # cold-meter side, one row per meter then broadcast
    cmeta = v.drop_duplicates(subset=[ID])[[ID]].reset_index(drop=True)
    tgt_v = numeric(cmeta[ID].astype(str)); tgt_L = cmeta[ID].astype(str).str.len().to_numpy(float)

    # diagnostic: does p6 already reach these meters?
    p6a = set(act[ID].astype(str).str[:6]); p6c = cmeta[ID].astype(str).str[:6]
    rec = dict(cutoff=cs, meters=len(cmeta), rows=len(v),
               p6_cov=float(p6c.isin(p6a).mean()),
               base=M.rmsle(y, T.to_raw(base_log)))
    truth = v.groupby(ID, observed=True)["l"].mean().reindex(cmeta[ID]).to_numpy()

    for K, k in GRID:
        adj, cov = knn_resid(act_v, act_L, resid, tgt_v, tgt_L, K, k)
        s = pd.Series(adj, index=cmeta[ID].to_numpy())
        add = v[ID].map(s).fillna(0.0).to_numpy()
        rec[f"K{K}_k{int(k)}"] = M.rmsle(y, T.to_raw(base_log + add))
    rec["knn_cov"] = float(cov.mean())
    # how much of the cold LEVEL residual does the layer explain, per meter?
    adj, _ = knn_resid(act_v, act_L, resid, tgt_v, tgt_L, 10, 10.0)
    bl = pd.Series(base_log, index=v[ID].to_numpy()).groupby(level=0).first().reindex(cmeta[ID]).to_numpy()
    rec["corr_resid_knn"] = float(np.corrcoef(truth - bl, adj)[0, 1])
    rows.append(rec)
    print(f"  {cs}  {rec['meters']:5,d} cold  p6cov {rec['p6_cov']:.1%}  "
          f"base {rec['base']:.4f}  K10k10 {rec['K10_k10']:.4f}  "
          f"corr(resid,knn) {rec['corr_resid_knn']:+.3f}", flush=True)

df = pd.DataFrame(rows)
print("\n=== mean cold RMSLE over five cutoffs (lower is better) ===")
cols = ["base"] + [f"K{K}_k{int(k)}" for K, k in GRID]
m = df[cols].mean()
for c in cols:
    wins = int((df[c] < df["base"]).sum())
    print(f"  {c:12s} {m[c]:.4f}   delta {m[c]-m['base']:+.4f}   wins {wins}/{len(df)}")
print(f"\nmean p6 coverage of cold meters by ACTIVE fleet: {df.p6_cov.mean():.1%}")
print(f"mean corr(cold level residual, knn adjustment): {df.corr_resid_knn.mean():+.3f}")
df.to_csv("/home/sarpowsky/Development/Projects/GDZ-DATATHON/models/_an/q17_results.csv", index=False)
