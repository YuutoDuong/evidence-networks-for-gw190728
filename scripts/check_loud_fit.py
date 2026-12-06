"""Is a network short of training signals, or short of capacity?  Its loss on training signals
against held-out ones, in bins of signal-to-noise ratio.

Usage:  check_loud_fit.py <cloud prior> <network> <seed>   (GWNET_BOX as for 07)

Every signal gets several fresh Gaussian-noise draws.  If the network had memorised its training
signals (too few of them), their loss would lie below that of held-out signals of the same
loudness; if the two agree, more of the same signals cannot help and the network itself must
change.
"""
import sys

import numpy as np
import torch
from torch import nn

import net
import sim

cloud, network, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
DRAWS, PER_SET = 4, 30_000
dets = list(net.NETWORKS[network])
model, cfg = net.load(net.MODELS / f"{cloud}_{network}_s{seed}.pt")
loud_dir = net.SIM.parent / f"simulations_loud{sim.SUFFIX}"
bce = nn.BCEWithLogitsLoss(reduction="none")
rng = np.random.default_rng(0)
bins = [0, 6, 10, 13, 16, 25, np.inf]


def rows(path, lo, hi, k):
    """k random rows of [lo, hi) (all of them if fewer), for the network's detectors."""
    idx = np.sort(rng.choice(np.arange(lo, hi), min(k, hi - lo), replace=False))
    return np.asarray(np.load(path, mmap_mode="r")[idx][:, dets])


def losses(z, label):
    """Noise-free SNR and mean loss over DRAWS noise draws of each signal."""
    x = torch.from_numpy(z).float()  # stored as (real, imaginary) pairs, float16
    snr = np.sqrt(x.square().sum((1, 2, 3)).numpy())
    out = np.zeros(len(x))
    gen = torch.Generator(device="cuda").manual_seed(1)
    with torch.no_grad():
        for _ in range(DRAWS):
            parts = []
            for a in range(0, len(x), 8192):
                xb = net.add_noise(x[a:a + 8192].cuda(), None, gen)
                parts.append(bce(model(xb), torch.full((len(xb),), float(label), device="cuda")).cpu().numpy())
            out += np.concatenate(parts) / DRAWS
    return snr, out


n = min(len(np.load(net.SIM / "vacuum.npy", mmap_mode="r")), len(np.load(net.SIM / f"{cloud}.npy", mmap_mode="r")))
n_val = n // 20
sets = {"training (main set)": (net.SIM, 0, n - n_val), "training (loud set)": (loud_dir, 0, None),
        "held out": (net.SIM, n - n_val, n)}
print(f"{cloud} {network} seed {seed} ({sim.BOX} box): mean loss per signal, {DRAWS} noise draws each")
print(f"{'set':22s} {'class':7s} " + " ".join(f"SNR {a:g}-{b:g}".rjust(14) for a, b in zip(bins[:-1], bins[1:])))
for name, (folder, lo, hi) in sets.items():
    for label, model_name in ((0, "vacuum"), (1, cloud)):
        path = folder / f"{model_name}.npy"
        if not path.exists():
            continue
        top = hi if hi is not None else len(np.load(path, mmap_mode="r"))
        snr, loss = losses(rows(path, lo, top, PER_SET), label)
        k = np.digitize(snr, bins) - 1
        cells = []
        for b in range(len(bins) - 1):
            sel = loss[k == b]
            cells.append(f"{sel.mean():.3f}+-{sel.std() / np.sqrt(max(len(sel), 1)):.3f}" if len(sel) > 20 else "-")
        print(f"{name:22s} {model_name[:7]:7s} " + " ".join(c.rjust(14) for c in cells), flush=True)
