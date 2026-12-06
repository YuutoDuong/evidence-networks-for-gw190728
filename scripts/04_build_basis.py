"""Build the SVD basis that compresses each detector's whitened 20-1024 Hz data to a few hundred numbers.

The basis is learned from 12,000 signals of the three boxed priors (vacuum, agnostic and
superradiance clouds), whitened with the event's PSDs.  On 2,100 other signals it reports
the energy (SNR^2) each basis size loses, and saves the largest basis to data/basis.npz;
later scripts keep its first columns.

From the repository root:
  OMP_NUM_THREADS=1 python scripts/04_build_basis.py
"""
import numpy as np

import sim

N_MAX = 800
SIZES = (100, 200, 300, 400, 600, 800)

fit, test = [], []
for model, seed in (("vacuum", 1), ("agnostic", 2), ("superradiance", 3)):
    fit.append(sim.generate(model, 4000, seed)[0])
    test.append(sim.generate(model, 700, seed + 10)[0])
fit, test = np.concatenate(fit), np.concatenate(test)
print(f"whitened signals: {fit.shape} to fit, {test.shape} to test", flush=True)

bases = {}
for k, det in enumerate(sim.DETECTORS):
    V = sim.svd_basis(fit[:, k], N_MAX).astype(np.complex64)
    bases[det] = V
    total = np.sum(np.abs(test[:, k]) ** 2, axis=1)  # SNR^2 of each test signal in this detector
    for n in SIZES:
        lost = total - np.sum(np.abs(test[:, k] @ V[:, :n].conj()) ** 2, axis=1)
        frac = lost / total
        print(f"{det} n={n:3d}: lost fraction median {np.median(frac):.1e}, 99% {np.quantile(frac, 0.99):.1e}, "
              f"max {frac.max():.1e}; lost SNR^2 at the event's SNR^2 (161): "
              f"median {161 * np.median(frac):.3f}, 99% {161 * np.quantile(frac, 0.99):.3f}", flush=True)

np.savez(sim.BASIS_FILE, **bases)
print(f"saved {sim.BASIS_FILE}")
