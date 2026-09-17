"""Q25 part 2: pool the per-seed predictions and price a k-seed average.

Reads whatever q25_results_pred_seed*.npy files q25_seedvar.py has produced,
so it is safe to run against a partial sweep. Predictions are the FINAL shipped
log-space vector (cold rows already routed to the prior).
"""
import glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "models/_an/q25_results"
files = sorted(glob.glob(f"{BASE}_pred_seed*.npy"))
if len(files) < 2:
    sys.exit(f"need >=2 seed files, found {len(files)}")
seeds = [int(re.search(r"seed(\d+)", f).group(1)) for f in files]
Z = np.vstack([np.load(f) for f in files])
is_cold = np.load(f"{BASE}_iscold.npy")
warm = ~is_cold
k_meas = len(files)
print(f"seeds pooled: {seeds}  ({k_meas})   rows {Z.shape[1]:,}  "
      f"cold {is_cold.sum():,} ({is_cold.mean():.2%})")

sd = Z.std(axis=0, ddof=1)
sig_rms = np.sqrt((sd[warm] ** 2).mean())      # the quantity the MSE arithmetic wants
print("\n=== per-row across-seed sd of the shipped log prediction ===")
print(f"cold rows : mean {sd[is_cold].mean():.10f}  max {sd[is_cold].max():.10f}"
      "   <- must be 0: routed deterministically to the prior")
print(f"warm rows : rms {sig_rms:.4f}  mean {sd[warm].mean():.4f}  "
      f"median {np.median(sd[warm]):.4f}  p90 {np.percentile(sd[warm],90):.4f}  "
      f"max {sd[warm].max():.4f}")

pair = [np.sqrt(((Z[i, warm] - Z[j, warm]) ** 2).mean())
        for i in range(k_meas) for j in range(i + 1, k_meas)]
print(f"\nRMS gap between two single-seed submissions (warm rows): "
      f"{np.mean(pair):.4f}  [{min(pair):.4f}, {max(pair):.4f}]")
print(f"mean prediction across seeds (raw scale): "
      f"{[round(float(np.expm1(z).clip(0).mean()),1) for z in Z]}")

# sampling error on sigma itself: sd of a chi distribution with k-1 df
rel = 1.0 / np.sqrt(2 * (k_meas - 1))
print(f"\nsigma sampling error at k={k_meas} seeds: +/-{rel:.0%} "
      f"=> sigma_rms in [{sig_rms*(1-rel):.4f}, {sig_rms*(1+rel):.4f}]")

COLD_SHARE, WARM, COLD = 0.2216, 0.656, 1.8409
board = np.sqrt(COLD_SHARE * COLD**2 + (1 - COLD_SHARE) * WARM**2)
print(f"\nboard identity check: {board:.5f}  (ledger #8 = 1.04212)")
print(f"\nexpected board gain from averaging k seeds (sigma_rms = {sig_rms:.4f}):")
rows = []
for k in [2, 3, 5, 10]:
    warm_k = np.sqrt(max(WARM**2 - sig_rms**2 * (1 - 1/k), 0.0))
    b = np.sqrt(COLD_SHARE * COLD**2 + (1 - COLD_SHARE) * warm_k**2)
    lo = np.sqrt(max(WARM**2 - (sig_rms*(1+rel))**2 * (1 - 1/k), 0.0))
    blo = np.sqrt(COLD_SHARE * COLD**2 + (1 - COLD_SHARE) * lo**2)
    print(f"  k={k:2d}: warm {WARM:.4f} -> {warm_k:.4f}   board {b-board:+.5f}"
          f"   (optimistic end of sigma: {blo-board:+.5f})")
    rows.append(dict(k=k, seeds_measured=k_meas, sigma_rms=sig_rms,
                     warm_before=WARM, warm_after=warm_k, board_delta=b-board))
print("\nGATE 2: needs |delta| >= 0.0025 at a 100% public board, 0.0055 at 20%.")
pd.DataFrame(rows).to_csv(f"{BASE}.csv", index=False)
print("wrote", f"{BASE}.csv")
