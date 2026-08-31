"""Q12b: PAIRED leaderboard noise.

The board compares two submissions on the SAME rows, so the relevant quantity
is the sampling sd of the DIFFERENCE in RMSLE, not of either score. Bootstrap
whole meters and recompute both scores on each resample.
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
raw = m.predict(Z[cols], num_iteration=m.best_iteration)
y = np.log1p(X[TARGET].to_numpy())
cold = X["is_cold"].to_numpy() == 1
seas = X["seas_dev"].fillna(0).to_numpy()

# arm A: old prior (g_nested)   arm B: active-fleet prior (g_nested_active)
pA = raw.copy(); pA[cold] = (X["g_nested"].to_numpy() + seas)[cold]
pB = raw.copy(); pB[cold] = (X["g_nested_active"].to_numpy() + seas)[cold]
eA, eB = (pA - y) ** 2, (pB - y) ** 2
print(f"arm A (old prior)    RMSLE {np.sqrt(eA.mean()):.5f}")
print(f"arm B (active prior) RMSLE {np.sqrt(eB.mean()):.5f}")
print(f"true paired effect   {np.sqrt(eB.mean())-np.sqrt(eA.mean()):+.5f}")

mid = pd.factorize(X[ID].to_numpy())[0]
G = mid.max() + 1
sA = np.bincount(mid, eA, G); sB = np.bincount(mid, eB, G)
n = np.bincount(mid, minlength=G).astype(float)

rng = np.random.default_rng(0)
def boot_pair(frac, B=800):
    k = max(1, int(round(G * frac)))
    d = np.empty(B); a = np.empty(B)
    for b in range(B):
        i = rng.integers(0, G, k)
        nn = n[i].sum()
        ra, rb = np.sqrt(sA[i].sum()/nn), np.sqrt(sB[i].sum()/nn)
        d[b] = rb - ra; a[b] = ra
    return d.std(), a.std()

print("\n=== sd of the DIFFERENCE vs sd of a single score ===")
print(f"{'public share':>14} {'meters':>7} {'sd(diff)':>10} {'sd(one score)':>14}  ratio")
scale = np.sqrt(len(y) / 714688)
for frac, lab in [(1.0, "100%"), (0.5, "50%"), (0.3, "30%"), (0.2, "20%"), (0.1, "10%")]:
    sd_d, sd_a = boot_pair(frac)
    print(f"{lab:>14} {int(G*frac):>7} {sd_d*scale/1:>10.5f} {sd_a*scale:>14.5f}"
          f"  {sd_a/sd_d:>5.0f}x")

print("\n  (scaled to the test frame's row count; a 100% public board means the"
      "\n   whole test set is scored, 30% means the public board is 30% of it)")

print("\n=== the ledger's moves against the PAIRED sd ===")
moves = [("#3 vs #1  (capacity)", 0.00181), ("#4 vs #3  (agronomy)", 0.00025),
         ("#5 vs #3  (cold bundle)", 0.01466), ("#6 vs #5  (active prior)", 0.01080),
         ("#2 vs #3  (capacity cut)", 0.02535)]
for frac, lab in [(1.0, "whole test"), (0.3, "30% public"), (0.2, "20% public")]:
    sd_d, _ = boot_pair(frac)
    sd = sd_d * scale
    print(f"  {lab:11s} sd(diff)={sd:.5f}: " +
          "  ".join(f"{nm.split()[0]}={dv/sd:.1f}s" for nm, dv in moves))
