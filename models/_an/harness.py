"""Shared model-free harness for cold-start prior experiments.

Protocol (the one that measured NEST_LAYERS and PRIOR_ACTIVE_DAYS):
  for each cutoff C:
    hist   = train[tarih <= C];  window = train[C < tarih <= C+122]
    cold   = meters in window whose FIRST EVER row is > C
    fit the prior on hist only; score it on the cold rows of window.
Validated: at C=2025-11-30 it reproduces the real fold's cold RMSLE
1.8690 (all-history prior) -> 1.8426 (active-fleet prior) exactly.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import data as D
from config import DATE, ID, TARGET

LOG = "lt"
HORIZON = 122
CUTOFFS = ["2025-08-31", "2025-09-30", "2025-10-31", "2025-11-30", "2025-12-31"]
META_COLS = [ID, "guc", "lokasyon", "il", "bolge", "ilce", "lok_depth",
             "tanim_p3", "tanim_p4", "tanim_p5", "tanim_p6", "tanim_len"]
_TR = None


def train():
    global _TR
    if _TR is None:
        t = D.load_train()
        t[LOG] = np.log1p(t[TARGET])
        _TR = t
    return _TR


def meta_table(tr=None, te=None):
    tr = train() if tr is None else tr
    te = D.load_test() if te is None else te
    return (pd.concat([tr[META_COLS], te[META_COLS]])
            .drop_duplicates(subset=[ID]).reset_index(drop=True))


def split(cutoff, horizon=HORIZON, tr=None):
    tr = train() if tr is None else tr
    c = pd.Timestamp(cutoff)
    hist = tr[tr[DATE] <= c]
    win = tr[(tr[DATE] > c) & (tr[DATE] <= c + pd.Timedelta(days=horizon))]
    seen = set(hist[ID].unique())
    return hist, win, win[~win[ID].isin(seen)]


def per_meter(hist, meta):
    g = hist.groupby(ID, observed=True)
    pm = g[LOG].mean().rename("lvl").reset_index()
    pm["n_obs"] = g[LOG].size().to_numpy()
    cut = hist[DATE].max()
    pm["stale"] = (cut - pm[ID].map(g[DATE].max())).dt.days
    pm["age"] = (cut - pm[ID].map(g[DATE].min())).dt.days
    return pm.merge(meta.drop_duplicates(subset=[ID]), on=ID, how="left")


def fit_nested(pm, layers, prior=None):
    prior = float(pm["lvl"].mean()) if prior is None else float(prior)
    fitted = np.full(len(pm), prior)
    tables = []
    for keys, k in layers:
        keys = list(keys)
        g = (pm.assign(_r=pm["lvl"].to_numpy() - fitted)
             .groupby(keys, observed=True)["_r"].agg(["mean", "size"]))
        adj = (g["mean"] * g["size"] / (g["size"] + k)).rename("_adj").reset_index()
        fitted = fitted + (pm[keys].merge(adj, on=keys, how="left")["_adj"]
                           .fillna(0.0).to_numpy())
        tables.append((keys, adj))
    return tables, prior


def apply_nested(X, tables, prior):
    est = np.full(len(X), float(prior))
    for keys, adj in tables:
        est = est + (X[keys].merge(adj, on=keys, how="left")["_adj"]
                     .fillna(0.0).to_numpy())
    return est


def seasonal_index(hist, meta, keys=("ilce",)):
    h = hist[[ID, DATE, LOG]].copy()
    h = h.merge(h.groupby(ID, observed=True)[LOG].mean().rename("_b"), on=ID, how="left")
    h["dev"] = h[LOG] - h["_b"]
    h["month"] = h[DATE].dt.month
    h = h.merge(meta[[ID] + [k for k in keys if k != ID]], on=ID, how="left")
    return (h.groupby(list(keys) + ["month"], observed=True)["dev"]
            .mean().rename("_s").reset_index())


def rmsle_log(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def r2_meter(cold, est_by_meter):
    tm = cold.groupby(ID, observed=True)[LOG].agg(["mean", "size"])
    e = np.asarray(tm.index.map(est_by_meter), dtype=float)
    y, w = tm["mean"].to_numpy(), tm["size"].to_numpy()
    ok = np.isfinite(e)
    y, w, e = y[ok], w[ok], e[ok]
    ybar = np.average(y, weights=w)
    return 1 - np.average((y - e) ** 2, weights=w) / np.average((y - ybar) ** 2, weights=w)
