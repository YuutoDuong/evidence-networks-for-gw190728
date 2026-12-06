"""Whiten and compress every usable 8-s noise segment of the downloaded strain.

Segments sit on the event's grid (EVENT_START + 8k).  Each is whitened with the
median-Welch PSD of the 512 s before it, as scalar_env does, and compressed with the
basis.  No noise is both trained on and tested with:
  * test: everything within 1400 s of the event (its PSD stretch and the injection
    study's noise lie there) and the odd 512-s blocks elsewhere;
  * train: the even 512-s blocks;
  * the event's own segment is in neither.
Loud-segment veto: about 0.5% of H1 and L1 segments hold lock losses or huge glitches
(compressed power up to 1e8, against ~800 for white noise) that the 1-s data-quality
flags miss.  Segments above twice their detector's median power are dropped; the limit
is saved, and the event and every injection are checked against the same rule.
Writes data/noise.npz: for each detector the segment starts, a train flag, the
compressed noise (segments x basis size, complex64), the power limit and the vetoed starts.

From the repository root:
  OMP_NUM_THREADS=1 python scripts/05_prepare_noise.py
"""
import multiprocessing as mp
import sys

import numpy as np

import paths
import sim

N_BASIS = int(sys.argv[1]) if len(sys.argv) > 1 else 400
PROJ = {det: np.ascontiguousarray(V.conj().T) for det, V in zip(sim.DETECTORS, sim.load_basis(n=N_BASIS))}
STRAIN = {det: sim.Strain(det) for det in sim.DETECTORS}  # loaded before the fork: workers share it


def starts(strain):
    """Starts of the usable segments on the event's grid, the event's own segment excluded."""
    first = int(np.ceil((strain.t0 + 512 - sim.EVENT_START) / 8))
    last = int(np.floor((strain.t0 + len(strain.good) - 8 - sim.EVENT_START) / 8))
    return [sim.EVENT_START + 8 * k for k in range(first, last + 1)
            if k != 0 and strain.usable(sim.EVENT_START + 8 * k)]


def compress(job):
    det, start = job
    ifo = STRAIN[det].ifo(start)
    return PROJ[det] @ sim.whiten(ifo, ifo.strain_data.frequency_domain_strain).astype(np.complex64)


if __name__ == "__main__":
    jobs = [(det, s) for det in sim.DETECTORS for s in starts(STRAIN[det])]
    with mp.get_context("fork").Pool(10) as pool:
        noise = pool.map(compress, jobs, chunksize=40)
    out = {}
    for det in sim.DETECTORS:
        idx = [i for i, (d, _) in enumerate(jobs) if d == det]
        s = np.array([jobs[i][1] for i in idx])
        z = np.array([noise[i] for i in idx], dtype=np.complex64)
        power = np.sum(np.abs(z) ** 2, axis=1)
        limit = 2 * np.median(power)
        keep = power < limit
        s, z = s[keep], z[keep]
        offset = s - sim.EVENT_START
        train = (np.abs(offset) >= 1400) & ((offset // 512) % 2 == 0)
        out[f"{det}_starts"], out[f"{det}_train"], out[f"{det}_noise"] = s, train, z
        out[f"{det}_power_limit"], out[f"{det}_vetoed"] = limit, np.array([jobs[i][1] for i in idx])[~keep]
        var = np.var(z, axis=0)  # per coefficient, across segments
        print(f"{det}: {len(s)} segments ({train.sum()} train, {(~train).sum()} test), {(~keep).sum()} vetoed "
              f"above power {limit:.0f}; coefficient variance median {np.median(var):.2f}, max {var.max():.2f} "
              f"(white noise: 2)")
    np.savez(paths.ROOT / "data" / "noise.npz", n_basis=N_BASIS, **out)
    print("saved data/noise.npz")
