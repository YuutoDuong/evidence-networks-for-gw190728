"""Simulate the training signals: whitened, compressed detector signals from the boxed priors.

For each model (vacuum, agnostic and superradiance clouds), N signals at the event's
time and geometry, saved as float16 in data/simulations/<model>.npy with shape
(signals, detectors, basis size, 2 = real and imaginary part), parameters in
<model>_params_<block>.npz.  No noise here: training adds a fresh noise segment each
time it uses a signal.  Written in blocks of 50,000; a rerun skips finished blocks.

A third argument, loud, makes the loud set instead (data/simulations_loud/, other seeds):
the same priors cut to distances below sim.LOUD_DISTANCE, so that signals as loud as
GW190728 are common; 07 weights them back to the prior.  (main makes the usual set.)
An optional list of models after it limits the run to those.

From the repository root:
  OMP_NUM_THREADS=1 python scripts/06_make_training_set.py 300000 400 main
  OMP_NUM_THREADS=1 python scripts/06_make_training_set.py 100000 400 loud
"""
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap

import paths
import sim

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500_000
N_BASIS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
LOUD = len(sys.argv) > 3 and sys.argv[3] == "loud"
ONLY = sys.argv[4:] or ("vacuum", "agnostic", "superradiance")
BLOCK = 50_000
OUT = paths.ROOT / "data" / (("simulations_loud" if LOUD else "simulations") + sim.SUFFIX)
OUT.mkdir(parents=True, exist_ok=True)
basis = sim.load_basis(n=N_BASIS)

for m, model in enumerate(("vacuum", "agnostic", "superradiance"), 1):
    if model not in ONLY:
        continue
    path = OUT / f"{model}.npy"
    arr = open_memmap(path, mode="r+" if path.exists() else "w+", dtype=np.float16,
                      shape=(N, len(sim.DETECTORS), N_BASIS, 2))
    for b, start in enumerate(range(0, N, BLOCK)):
        done = OUT / f"{model}_params_{b:03d}.npz"  # written last, so it marks a finished block
        if done.exists():
            continue
        t = time.time()
        seed = 1000 * m + 500 * LOUD + 100 * bool(sim.SUFFIX) + b
        sig, rows = sim.generate(model, min(BLOCK, N - start), seed=seed, basis=basis, loud=LOUD)
        arr[start:start + len(sig)] = np.stack([sig.real, sig.imag], axis=-1)
        arr.flush()
        np.savez(done, **{k: np.array([r[k] for r in rows]) for k in rows[0]})
        print(f"{model} block {b}: {len(sig)} signals in {time.time() - t:.0f} s", flush=True)
    del arr
print("done")
