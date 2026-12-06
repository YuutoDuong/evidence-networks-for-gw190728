"""Train one evidence network: ln B (cloud : vacuum) for GW190728-like data.

Usage:  07_train.py <cloud prior: agnostic | superradiance> <network: HL | HLV> <seed> [epochs]

Signals come from data/simulations (vacuum and the cloud prior, equal numbers).  Each
time a signal is used it gets fresh stationary Gaussian noise, so the network cannot
memorise the noise; it learns the ln B that nested sampling with bilby's Gaussian
likelihood computes.  (On our 3.5 hours of real training noise per detector it memorised
the noise within five epochs: GUIDE.md, Section 7.)  The last 5% of the signals are the
validation set, checked in Gaussian noise and in real noise (every segment of 05, drawn
the same way at every check).  Saves models/<prior>_<network>_s<seed>.pt and logs the
losses.

If data/simulations_loud holds both models (06 ... loud), its signals join the training
set and every signal is weighted by prior / training distribution, a function of its
distance alone: the training set is then a mixture of the prior and the prior cut to
distances below sim.LOUD_DISTANCE, and the weighted loss has the same minimum as the loss
on the prior, so the network still learns the prior's ln B, with several times more loud
signals to learn it from.

A signal with non-finite values is zeroed and given zero weight.  The one found so far
(superradiance loud set, row 98581) is a failure of the waveform approximant itself, |h| ~ 1e17 at
786 Hz for a nearly aligned, high-spin, mass-ratio-0.17 binary, which overflows the compression.
Bilby gives such a waveform zero likelihood for any real data, so dropping it changes ln B by
the prior mass of such points, a few times 1e-6 (one in 400,000 superradiance draws).  Without this, one NaN made every superradiance
network NaN from the first epoch.

The first layer holds TEMPLATES complex templates, each cut into BANDS frequency bands (net.py), and
starts from simulated signals (half vacuum, half cloud, from the loud set if there is one): a
matched-filter bank from the first step, which training then refines.  The first networks used
whole templates from random starts (BANDS = 1); at the event's loudness they were calibrated but
coarse, and fitted held-out signals as well as their training signals (check_loud_fit.py), so
they lacked the means, not the data (GUIDE.md, Section 8).

From the repository root:
  python scripts/07_train.py agnostic HL 0
"""
import sys
import time

import numpy as np
import torch
from torch import nn

import net
import sim

cloud, network, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 60
BATCH, LR = 2048, 1e-3
# Loud data weigh more in the loss: u = 1 + (power above the noise's) / POWER_SCALE, between 1 and
# POWER_MAX (GW190728, SNR^2 ~ 160: about 5).  A weight that depends on the data alone leaves the
# minimum of the loss where it was, P(cloud | d) at every d, so the network still learns ln B; it
# only spends more of its capacity on loud signals, which are 5% of the prior but all of the
# event and its injections.
POWER_SCALE, POWER_MAX = 40.0, 8.0
# Band edges where the signals' mean power reaches these fractions: six bands of equal power.  Cutting
# the lowest (20-52 Hz, where a cloud's dephasing lives) into three more did not help (GUIDE.md, Section 7).
TEMPLATES, BAND_CUTS = 512, (1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6)
BANDS = len(BAND_CUTS) + 1
LOUD = net.SIM.parent / f"simulations_loud{sim.SUFFIX}"
dets = list(net.NETWORKS[network])
device = "cuda"
torch.manual_seed(seed)
net.MODELS.mkdir(parents=True, exist_ok=True)  # now, not after an hour of training


def load(folder, name):
    """A model's simulated signals (memory-mapped) and their distances; every block must be finished,
    since unfinished blocks of 06 would read as zeros."""
    arr = np.load(folder / f"{name}.npy", mmap_mode="r")
    files = sorted(folder.glob(f"{name}_params_*.npz"))
    assert len(files) == -(-len(arr) // 50_000), f"{folder.name}/{name}: {len(files)} blocks simulated so far"
    return arr, np.concatenate([np.load(f)["luminosity_distance"] for f in files])


(vac, d_vac), (cld, d_cld) = load(net.SIM, "vacuum"), load(net.SIM, cloud)
n = min(len(vac), len(cld))
n_val, n_basis = n // 20, vac.shape[2]
has_loud = all((LOUD / f"{name}.npy").exists() for name in ("vacuum", cloud))
if has_loud:
    (lvac, ld_vac), (lcld, ld_cld) = load(LOUD, "vacuum"), load(LOUD, cloud)
    n_loud = min(len(lvac), len(lcld))
    assert max(ld_vac.max(), ld_cld.max()) < sim.LOUD_DISTANCE, "loud set made with another distance cut"
else:
    n_loud = 0
lam, p_cut = n_loud / (n - n_val + n_loud), sim.loud_fraction()


def weight(d):
    """Prior / training distribution for signals at distances d (1 without a loud set)."""
    return torch.from_numpy(1.0 / ((1 - lam) + lam * (d < sim.LOUD_DISTANCE) / p_cut)).float()


def stack(parts):
    """Rows [lo, hi) of each (array, lo, hi) in turn, for the chosen detectors, filled in place
    (float16, CPU), so memory never holds two copies; rows with non-finite values are zeroed and
    their indices returned."""
    out = torch.empty((sum(hi - lo for _, lo, hi in parts), len(dets), n_basis, 2), dtype=torch.float16)
    k, bad = 0, []
    for arr, lo, hi in parts:
        for a in range(lo, hi, 50_000):
            b = min(a + 50_000, hi)
            out[k:k + b - a] = torch.from_numpy(np.asarray(arr[a:b][:, dets]))
            rows = k + (~torch.isfinite(out[k:k + b - a])).flatten(1).any(1).nonzero().flatten()
            out[rows] = 0
            bad += rows.tolist()
            k += b - a
    return out, bad


main, loud = [(vac, 0, n - n_val), (cld, 0, n - n_val)], ([(lvac, 0, n_loud), (lcld, 0, n_loud)] if has_loud else [])
(X, bad), (Xv, bad_val) = stack(main + loud), stack([(vac, n - n_val, n), (cld, n - n_val, n)])
assert not bad_val, f"non-finite validation signals {bad_val}"
y = torch.cat([torch.zeros(n - n_val), torch.ones(n - n_val), torch.zeros(n_loud), torch.ones(n_loud)])
w = torch.cat([weight(d_vac[:n - n_val]), weight(d_cld[:n - n_val])]
              + ([weight(ld_vac[:n_loud]), weight(ld_cld[:n_loud])] if has_loud else []))
w[bad] = 0
yv = torch.cat([torch.zeros(n_val), torch.ones(n_val)]).to(device)
real_pools = net.noise_pools(dets, "all", n_basis, device)
print(f"{cloud} {network} seed {seed}: {len(X)} training signals ({2 * n_loud} from the loud set, weights "
      f"{w.min():.2f}-{w.max():.2f}, mean {w.mean():.3f}; {len(bad)} non-finite, weight 0) and {len(Xv)} "
      f"validation signals, basis {n_basis}, real noise segments per detector (validation) "
      f"{[len(p) for p in real_pools]}", flush=True)

model = net.EvidenceNet(len(dets) * n_basis * 2, templates=TEMPLATES, bands=BANDS).to(device)
rng, skip = np.random.default_rng(seed), set(bad)
first, per = (2 * (n - n_val), n_loud) if has_loud else (0, n - n_val)  # rows of each model's signals in X
start = []
for part, k in ((first, TEMPLATES // 2), (first + per, TEMPLATES - TEMPLATES // 2)):
    start += [i for i in (part + rng.permutation(per)).tolist() if i not in skip][:k]
h, edges = net.signal_templates(X[sorted(start)].numpy(), BAND_CUTS, dets, n_basis)
model.templates.set_templates(h)
print(f"templates: {TEMPLATES} simulated signals in {BANDS} bands, edges {np.round(edges, 1).tolist()} Hz", flush=True)
loss_fn = nn.BCEWithLogitsLoss()
train_loss = nn.BCEWithLogitsLoss(reduction="none")
opt = torch.optim.Adam(model.parameters(), lr=LR)
scaler = torch.amp.GradScaler(device)
steps_per_epoch = len(X) // BATCH
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch)


def validation_loss(pools):
    gen = torch.Generator(device=device).manual_seed(12345)  # the same noise draws every time
    model.eval()
    total = 0.0
    with torch.no_grad():
        for a in range(0, len(Xv), 8192):
            xb = net.add_noise(Xv[a:a + 8192].to(device).float(), pools, gen)
            total += loss_fn(model(xb), yv[a:a + 8192]).item() * len(xb)
    model.train()
    return total / len(Xv)


t0 = time.time()
for epoch in range(epochs):
    perm = torch.randperm(len(X))
    running = 0.0
    for i in range(steps_per_epoch):
        idx = perm[i * BATCH:(i + 1) * BATCH]
        xb = net.add_noise(X[idx].to(device).float())
        u = (1 + (xb.square().sum((1, 2, 3)) - xb[0].numel()) / POWER_SCALE).clamp(1, POWER_MAX)
        # Half-precision products (1.7 times faster): their rounding, ~1e-3 of each input, is far below the
        # unit noise in every input.  Validation and every later use run in full precision.
        with torch.autocast(device, dtype=torch.float16):
            out = model(xb)
        per = train_loss(out.float(), y[idx].to(device)) * w[idx].to(device)  # loss under the prior
        loss = (per * u).mean()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        running += per.mean().item()
    if epoch % 5 == 4 or epoch == epochs - 1:
        print(f"epoch {epoch + 1}: train loss {running / steps_per_epoch:.4f}, validation loss "
              f"{validation_loss(None):.4f} (Gaussian noise), {validation_loss(real_pools):.4f} (real noise), "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)

path = net.MODELS / f"{cloud}_{network}_s{seed}.pt"
torch.save(dict(state=model.state_dict(), config=dict(cloud=cloud, network=network, seed=seed, epochs=epochs,
                                                       n_basis=n_basis, n_train=len(X), n_loud=2 * n_loud,
                                                       power_scale=POWER_SCALE, power_max=POWER_MAX,
                                                       templates=TEMPLATES, bands=BANDS, band_edges=edges.tolist(),
                                                       noise="gaussian")), path)
print(f"saved {path}")
