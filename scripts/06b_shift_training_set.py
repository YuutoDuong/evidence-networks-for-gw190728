"""Move simulated training signals into the time box of sim.prior, without simulating them again.

Used once, for the sets made with the first time box (geocentre time EVENT_GPS +- 10 ms,
which GW190728 is not in: GUIDE.md, Section 5), which it moved into the H1-arrival box of
+-5 ms (data/simulations_5ms).  The final box also restricts the sky, which a time shift
cannot do, so its sets were simulated afresh by 06.

A signal's coalescence time enters only as a phase ramp: moving it by tau multiplies every
detector's frequency series by exp(-2 pi i f tau) (the antenna patterns turn with the Earth by
1e-4 degrees, which is ignored).  Each signal keeps its other parameters, gets a new H1 arrival
time drawn uniformly in the box, and is rebuilt from the source's basis (which holds all but
~1e-5 of its energy), shifted, and compressed with data/basis.npz.  The new set has the
distribution 06 would draw.  The check at the end compares converted signals with signals
simulated directly.

Usage: 06b_shift_training_set.py <source folder> <source basis> <destination folder> <models...>
(folder and basis names inside data/); writes <destination>/<model>.npy and
<model>_params_<block>.npz, resumable per block.  From the repository root:
  python scripts/06b_shift_training_set.py \
      simulations_old_box basis_old_box.npz simulations vacuum agnostic superradiance
"""
import sys
import time
import zlib

import numpy as np
import torch
from numpy.lib.format import open_memmap

import paths
import sim
from scalar_env import data as sd

OLD = paths.ROOT / "data" / sys.argv[1]
OLD_BASIS = paths.ROOT / "data" / sys.argv[2]
NEW = paths.ROOT / "data" / sys.argv[3]
BLOCK, CHUNK = 50_000, 2_500
SEED = {"vacuum": 1, "agnostic": 2, "superradiance": 3}
DEV = "cuda"


def shift(z, tau, f, v_old, v_new):
    """Compressed signals z (n x detectors x basis, complex) moved by tau seconds (n)."""
    ramp = torch.exp(-2j * np.pi * torch.outer(tau, f)).to(torch.complex64)  # n x frequencies
    return torch.stack([((z[:, d] @ v_old[d].T) * ramp) @ v_new[d].conj() for d in range(z.shape[1])], 1)


def convert(model):
    old = np.load(OLD / f"{model}.npy", mmap_mode="r")
    n, n_det, n_basis, _ = old.shape
    v_old = [torch.from_numpy(V).to(DEV) for V in sim.load_basis(OLD_BASIS, n_basis)]
    v_new = [torch.from_numpy(V).to(DEV) for V in sim.load_basis(n=n_basis)]
    freq = np.arange(int(sd.SAMPLE_RATE * sim.DURATION) // 2 + 1) / sim.DURATION
    freq = freq[(freq >= sd.F_LOW) & (freq <= sd.F_HIGH)]
    assert len(freq) == v_old[0].shape[0], "frequency band does not match the basis"
    f = torch.from_numpy(freq).to(DEV)  # float64, so the phase 2 pi f tau stays exact
    path = NEW / f"{model}.npy"
    NEW.mkdir(exist_ok=True)
    new = open_memmap(path, mode="r+" if path.exists() else "w+", dtype=np.float16, shape=old.shape)
    for b, start in enumerate(range(0, n, BLOCK)):
        done = NEW / f"{model}_params_{b:03d}.npz"  # written last, so it marks a finished block
        if done.exists():
            continue
        if not (OLD / f"{model}_params_{b:03d}.npz").exists():  # never finished in the old box
            print(f"{model} block {b}: not in the old set; 06 will simulate it in the new box", flush=True)
            continue
        t = time.time()
        p = dict(np.load(OLD / f"{model}_params_{b:03d}.npz"))
        tc = p["geocent_time"]
        rng = np.random.default_rng([SEED[model], b, zlib.crc32(OLD.name.encode())])  # new draws per source set
        t_h1 = sim.T_H1 + rng.uniform(-sim.BOX_H1_TIME, sim.BOX_H1_TIME, len(tc))
        tau = t_h1 - (tc + sim.h1_delay(p["ra"], p["dec"], tc))
        for a in range(0, len(tc), CHUNK):
            x = torch.from_numpy(np.asarray(old[start + a:start + a + CHUNK], dtype=np.float32)).to(DEV)
            z = shift(torch.complex(x[..., 0], x[..., 1]), torch.from_numpy(tau[a:a + CHUNK]).to(DEV), f, v_old, v_new)
            new[start + a:start + a + len(z)] = torch.stack([z.real, z.imag], -1).cpu().numpy().astype(np.float16)
        new.flush()
        np.savez(done, **{**p, "geocent_time": tc + tau})
        print(f"{model} block {b}: {len(tc)} signals shifted in {time.time() - t:.0f} s", flush=True)
    del new
    check(model, n_basis)


def check(model, n_basis, k=12):
    """Converted signals against the same parameters simulated directly in the new box."""
    new = np.load(NEW / f"{model}.npy", mmap_mode="r")
    p = np.load(NEW / f"{model}_params_000.npz")
    signals = sim.Signals(basis=sim.load_basis(n=n_basis))
    errors = []
    for i in np.random.default_rng(0).choice(BLOCK, k, replace=False):
        direct = signals.compressed({key: float(p[key][i]) for key in p.files}, model != "vacuum")
        converted = new[i, ..., 0].astype(np.float64) + 1j * new[i, ..., 1]
        errors.append(np.linalg.norm(converted - direct) / np.linalg.norm(direct))
    print(f"{model}: converted vs direct simulation, relative error median {np.median(errors):.1e}, "
          f"max {np.max(errors):.1e}", flush=True)
    assert np.max(errors) < 1e-2, "conversion does not reproduce direct simulation"


if __name__ == "__main__":
    for model in sys.argv[4:]:
        convert(model)
