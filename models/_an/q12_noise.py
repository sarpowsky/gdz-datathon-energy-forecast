"""Q12: how big is leaderboard noise, and how much bigger if the public board
is only a subset of the test set?

Bootstrap the primary fold's validation predictions, clustered by meter (errors
cluster within a meter -- ~122 rows each), to get the sampling sd of RMSLE at a
given row count. Then scale to candidate public-LB shares.
"""
import sys
sys.path.insert(0, "/home/sarpowsky/Development/Projects/GDZ-DATATHON/src")
import lightgbm as lgb, numpy as np, pandas as pd
import data as D, features as F, train as T
from config import DATE, ID, TARGET

tr = D.load_train()
cut = pd.Timestamp("2025-11-30")
hist = tr[tr[DATE] <= cut]
valid = tr[(tr[DATE] >= "2025-12-01") & (tr[DATE] <= "2026-03-31")]
X = F.build(hist, valid, cut)
m = lgb.Booster(model_file="/home/sarpowsky/Development/Projects/GDZ-DATATHON/"
                           "models/lgb_dec_mar_2026_agrilite_actprior.txt")
cols = m.feature_name()
Z = X.copy()
for c in cols:
    if c in F.CAT_COLS:
        Z[c] = Z[c].astype("string").astype("category")
p = T.apply_cold_prior(m.predict(Z[cols], num_iteration=m.best_iteration), X, 0.0, 1.0)
err = (p - np.log1p(X[TARGET].to_numpy())) ** 2
mid = X[ID].to_numpy()

rng = np.random.default_rng(0)
groups = pd.Series(err).groupby(mid)
gs = groups.sum().to_numpy()
gn = groups.size().to_numpy()
G = len(gs)
print(f"fold rows {len(err):,}, meters {G:,}, RMSLE {np.sqrt(err.mean()):.5f}")

def boot(frac, B=400):
    """Resample whole meters to `frac` of the fold's meter count."""
    k = max(1, int(round(G * frac)))
    out = np.empty(B)
    for b in range(B):
        i = rng.integers(0, G, k)
        out[b] = np.sqrt(gs[i].sum() / gn[i].sum())
    return out.std()

print("\n=== clustered (by-meter) bootstrap sd of RMSLE ===")
print("  a run scored on this many rows has this much pure sampling noise\n")
rows = []
for frac, lab in [(1.0, "whole fold"), (0.5, "50%"), (0.3, "30%"), (0.2, "20%"),
                  (0.1, "10%")]:
    sd = boot(frac)
    rows.append(dict(share=lab, meters=int(G*frac), approx_rows=int(len(err)*frac), sd=sd))
r = pd.DataFrame(rows)
print(r.round(5).to_string(index=False))

sd_full = r.loc[0, "sd"]
print(f"\n=== scaled to the test frame ({714688:,} rows, 7,036 meters) ===")
print("  RMSLE sampling sd if the PUBLIC leaderboard scores this share of test:\n")
scale = np.sqrt(len(err) / 714688)     # more rows -> less noise
for share, lab in [(1.0, "100% (whole test)"), (0.5, "50%"), (0.3, "30%"),
                   (0.2, "20%"), (0.1, "10%")]:
    sd = sd_full * scale / np.sqrt(share)
    print(f"    {lab:20s} sd ~ {sd:.5f}   2sd = {2*sd:.5f}")

print("\n=== the ledger's own moves, in units of that sd ===")
moves = [("#3 vs #1", 0.00181), ("#4 vs #3 (agronomy)", 0.00025),
         ("#5 vs #3 (cold-start bundle)", 0.01466), ("#6 vs #5 (active prior)", 0.01080),
         ("#2 vs #3 (capacity cut)", 0.02535)]
for share, lab in [(1.0, "whole test"), (0.3, "30% public"), (0.2, "20% public")]:
    sd = sd_full * scale / np.sqrt(share)
    s = "  ".join(f"{n}={d/sd:.1f}s" for n, d in moves)
    print(f"  assuming {lab:11s} (sd {sd:.5f}): {s}")
