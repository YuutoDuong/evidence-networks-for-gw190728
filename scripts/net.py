"""The evidence network, the noise it trains on, and its calibration check.

Input: compressed whitened data, detectors x basis size x 2 (real, imaginary part).
Output: one logit.  Trained with binary cross-entropy on equal numbers of vacuum
(label 0) and cloud (label 1) simulations, the best possible logit is
ln p(d | cloud) - ln p(d | vacuum), the Bayes factor between the two boxed priors.
"""
import os

import numpy as np
import torch
from torch import nn

import paths
import sim

SIM = paths.ROOT / "data" / f"simulations{sim.SUFFIX}"
# GWNET_TRIAL=<name> sends a trial's networks to models/trials/<name>/ and 08's results to results/trials/<name>/
TRIAL = os.environ.get("GWNET_TRIAL")
MODELS = paths.ROOT / "models" / (f"trials/{TRIAL}" if TRIAL else "") / (sim.BOX if sim.SUFFIX else "")
RESULTS = paths.ROOT / "results" / (f"trials/{TRIAL}" if TRIAL else "")
NETWORKS = {"HL": (0, 1), "HLV": (0, 1, 2)}  # indices into sim.DETECTORS = (H1, L1, V1)


class Block(nn.Module):
    """Residual block, x + f(x): each block learns a correction to what came before."""

    def __init__(self, width):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x):
        return x + self.f(x)


class Templates(nn.Module):
    """K learned complex templates h_k, each spanning all detectors.  Returns the real and
    imaginary parts of the inner products <h_k, d> and their moduli |<h_k, d>|: matched-filter
    outputs maximised over phase, the quantities the likelihood ratio is made of.  A plain
    linear layer gives only real parts and must learn the modulus from many units.

    With bands > 1 every template is cut into B frequency bands (B linked templates that sum to
    the whole one).  The layer then also returns each band's modulus and the phase of each band
    relative to the next, c_b conj(c_b+1) / sqrt(|c_b| |c_b+1| + 1): phase-invariant numbers that
    a dephasing changes.  A cloud shifts the phase at low frequency against the rest of the
    signal, which one whole-band overlap averages away; the chi-squared test of matched-filter
    searches splits templates into bands for the same reason."""

    def __init__(self, n_complex, k, bands=1):
        super().__init__()
        self.k, self.b = k, bands
        self.re = nn.Linear(n_complex, k * bands, bias=False)  # template h = re + i im
        self.im = nn.Linear(n_complex, k * bands, bias=False)

    def n_out(self):
        return self.k * (3 if self.b == 1 else 3 * self.b + 1)

    def forward(self, x):
        dr, di = x[..., 0].flatten(1), x[..., 1].flatten(1)
        cr = (self.re(dr) + self.im(di)).view(-1, self.k, self.b)  # <h, d> = sum conj(h) d, per band
        ci = (self.re(di) - self.im(dr)).view(-1, self.k, self.b)
        fr, fi = cr.sum(2), ci.sum(2)
        whole = [fr, fi, torch.sqrt(fr ** 2 + fi ** 2 + 1e-6)]
        if self.b == 1:
            return torch.cat(whole, 1)
        mod = torch.sqrt(cr ** 2 + ci ** 2 + 1e-6)
        scale = torch.sqrt(mod[..., :-1] * mod[..., 1:] + 1)
        pr = (cr[..., :-1] * cr[..., 1:] + ci[..., :-1] * ci[..., 1:]) / scale
        pi = (ci[..., :-1] * cr[..., 1:] - cr[..., :-1] * ci[..., 1:]) / scale
        return torch.cat(whole + [mod.flatten(1), pr.flatten(1), pi.flatten(1)], 1)

    def set_templates(self, h):
        """Start from given templates h (k x bands x inputs, complex), e.g. simulated signals."""
        w = torch.from_numpy(np.ascontiguousarray(h.reshape(self.k * self.b, -1)))
        with torch.no_grad():
            self.re.weight.copy_(w.real.float())
            self.im.weight.copy_(w.imag.float())


class EvidenceNet(nn.Module):
    def __init__(self, n_in, width=256, blocks=4, templates=512, bands=1):
        super().__init__()
        self.templates = Templates(n_in // 2, templates, bands)
        self.layers = nn.Sequential(nn.Linear(self.templates.n_out(), 512), nn.SiLU(), nn.Linear(512, width), nn.SiLU(),
                                    *[Block(width) for _ in range(blocks)],
                                    nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x):
        return self.layers(self.templates(x)).squeeze(1)


def noise_pools(dets, split, n_basis, device):
    """Compressed real noise segments of each detector index in `dets`, as float tensors
    (segments x n_basis x 2) on `device`.  split: 'all', or 05's 'train' / 'test' halves
    (used only by the real-noise exercise of GUIDE.md, Section 7)."""
    f = np.load(paths.ROOT / "data" / "noise.npz")
    pools = []
    for k in dets:
        det = sim.DETECTORS[k]
        keep = {"all": slice(None), "train": f[f"{det}_train"], "test": ~f[f"{det}_train"]}[split]
        z = f[f"{det}_noise"][keep][:, :n_basis]
        pools.append(torch.from_numpy(np.stack([z.real, z.imag], -1)).float().to(device))
    return pools


def add_noise(x, pools=None, gen=None):
    """x (batch x detectors x n x 2) plus noise, in place.  pools=None: stationary Gaussian
    noise (unit variance per real number, as whitened noise has), fresh every call, the
    noise the networks train on and nested sampling assumes.  Otherwise, for every sample,
    an independent random real segment in each detector: detectors drawn independently are
    time slides."""
    if pools is None:
        return x.add_(torch.randn(x.shape, device=x.device, generator=gen))
    for d, pool in enumerate(pools):
        x[:, d] += pool[torch.randint(len(pool), (len(x),), device=pool.device, generator=gen)]
    return x


def load(path, device="cuda"):
    """A saved network and its config."""
    saved = torch.load(path, map_location=device, weights_only=False)
    cfg = saved["config"]
    model = EvidenceNet(len(NETWORKS[cfg["network"]]) * cfg["n_basis"] * 2, templates=cfg.get("templates", 512),
                        bands=cfg.get("bands", 1)).to(device)
    model.load_state_dict(saved["state"])
    return model.eval(), cfg


def signal_templates(z, cuts, dets, n_basis):
    """Templates cut from noise-free simulated signals z (k x detectors x n_basis x 2, real and
    imaginary parts), each normalised to unit norm over the detectors, so that its overlap with data
    is a matched-filter SNR: (k x bands x detectors x n_basis complex) and the band edges in Hz.
    The band edges are where the signals' mean power reaches the fractions `cuts` of its total."""
    h = z[..., 0].astype(np.complex64) + 1j * z[..., 1].astype(np.complex64)
    h /= np.sqrt((np.abs(h) ** 2).sum((1, 2), keepdims=True))
    basis = [sim.load_basis(n=n_basis)[d] for d in dets]  # bins x n_basis per detector
    freqs = sim.sd.F_LOW + np.arange(len(basis[0])) / sim.DURATION
    power = sum(np.mean(np.abs(h[:, j] @ V.T) ** 2, 0) for j, V in enumerate(basis))  # mean |h(f)|^2
    cum = np.cumsum(power) / power.sum()
    cuts = np.searchsorted(cum, cuts)
    edges = np.r_[freqs[0], freqs[cuts], freqs[-1]]
    out = np.zeros((len(h), len(cuts) + 1, len(dets), n_basis), np.complex64)
    for j, V in enumerate(basis):
        for b, (lo, hi) in enumerate(zip(np.r_[0, cuts], np.r_[cuts, len(freqs)])):
            out[:, b, j] = (h[:, j] @ V[lo:hi].T) @ V[lo:hi].conj()  # V^H P_b V h, as rows
    assert np.allclose(out.sum(1), h, atol=1e-3), "bands do not add up to the templates"
    return out, edges


def coverage(lnb, labels, bins=10):
    """Blind coverage test: among samples given P(cloud) = p = sigmoid(ln B), a fraction p
    must be clouds.  Returns (mean p, observed fraction, binomial error, count) per
    non-empty bin of width 1/bins, and chi^2 per bin."""
    p = 1 / (1 + np.exp(-np.asarray(lnb, float)))
    k = np.minimum((p * bins).astype(int), bins - 1)
    cnt = np.bincount(k, minlength=bins)
    used = cnt > 0
    pbar = np.bincount(k, weights=p, minlength=bins)[used] / cnt[used]
    frac = np.bincount(k, weights=labels, minlength=bins)[used] / cnt[used]
    err = np.sqrt(pbar * (1 - pbar) / cnt[used])
    return pbar, frac, err, cnt[used], float(np.sum(((frac - pbar) / err) ** 2) / used.sum())
