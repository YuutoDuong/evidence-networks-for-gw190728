"""Can a network see clouds like scalar_env's cloud injections (alpha 0.12, rho 1.9e7)?

Compares the network's ln B, in fresh Gaussian noise, for simulated signals of equal
loudness (noise-free SNR 10-16, GW190728's range): vacuum signals, clouds near the
injections' parameters (alpha 0.09-0.15, rho 1-3e7), and all clouds.  If the injection-like
clouds score like vacuum signals, the network cannot tell them apart even in its own
training distribution.

From the repository root:
  python scripts/check_subtle_clouds.py [network file]
"""
import json
import sys

import numpy as np
import torch

import net
import paths

path = sys.argv[1] if len(sys.argv) > 1 else net.MODELS / "agnostic_HL_s0.pt"
model, cfg = net.load(path)
corr = json.loads((paths.ROOT / "results" / "corrections.json").read_text())[cfg["cloud"]]
dets = list(net.NETWORKS[cfg["network"]])


def column(name, key):
    return np.concatenate([np.load(f)[key] for f in sorted(net.SIM.glob(f"{name}_params_*.npz"))])


def scores(name, idx):
    """(noise-free SNR, network ln B in one Gaussian-noise draw) of signals idx with SNR 10-16."""
    arr = np.load(net.SIM / f"{name}.npy", mmap_mode="r")
    x = torch.from_numpy(np.asarray(arr[np.sort(idx)][:, dets])).float().cuda()
    snr = x.square().sum((1, 2, 3)).sqrt()
    x = x[(snr > 10) & (snr < 16)]
    gen = torch.Generator(device="cuda").manual_seed(1)
    with torch.no_grad():
        out = torch.cat([model(net.add_noise(x[a:a + 4096], None, gen)) for a in range(0, len(x), 4096)])
    return out.cpu().numpy() + corr


d_vac, d_cld = column("vacuum", "luminosity_distance"), column(cfg["cloud"], "luminosity_distance")
alpha, rho = column(cfg["cloud"], "alpha_cloud"), column(cfg["cloud"], "rho_phi")
near = (alpha > 0.09) & (alpha < 0.15) & (rho > 1e7) & (rho < 3e7)
groups = {"vacuum": scores("vacuum", np.flatnonzero(d_vac < 1100)),
          "injection-like clouds": scores(cfg["cloud"], np.flatnonzero(near & (d_cld < 1100))),
          "all clouds": scores(cfg["cloud"], np.flatnonzero(d_cld < 1100))}
print(f"{path}: network ln B at noise-free SNR 10-16, one Gaussian-noise draw each")
for name, s in groups.items():
    q = np.quantile(s, [0.1, 0.5, 0.9])
    print(f"  {name:22s} n={len(s):6d}  10/50/90%: {q[0]:6.2f} {q[1]:6.2f} {q[2]:6.2f}")
for name in ("injection-like clouds", "all clouds"):  # chance that a cloud outscores a vacuum signal
    auc = np.mean(groups[name][:, None] > groups["vacuum"][None, :2000])
    print(f"  AUC {name} vs vacuum: {auc:.3f}")
