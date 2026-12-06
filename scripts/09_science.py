"""GW190728 with the evidence networks: its ln B, its backgrounds, and the power to see a cloud.

1. Event: ln B (full prior, as scalar_env reports it) of every network ensemble.
2. Matched null: vacuum signals drawn from the event's own vacuum posterior (scalar_env's
   run gw190728_vacuum), each with fresh combinations of real noise (every segment of 05:
   the networks trained on Gaussian noise, so all of it is unseen).  The event's
   false-alarm probability (FAP) is the fraction of the null at or above its ln B.  The
   event's posterior with the noise replaced is the null scalar_env's review found right
   for a statistic that depends on the posterior.
3. Virgo time slides: the event's own H1 and L1 data with Virgo's replaced by every
   Virgo segment of 05; the event's rise ln B(HLV) - ln B(HL) against the slides'.
4. Power: cloud signals (scalar_env's cloud campaign: alpha 0.12, rho 1.9e7 g/cm^3) at the
   event's posterior, in real noise: the fraction above the null's 90% and 99% points.
Writes results/science.json and figures in results/science/.

From the repository root (an optional argument scales the numbers of signals, e.g. 0.01 for a
quick test run):
  OMP_NUM_THREADS=1 python scripts/09_science.py
"""
import importlib
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import net  # noqa: E402
import paths  # noqa: E402
import sim  # noqa: E402

validate = importlib.import_module("08_validate")  # ensembles, logits, corrections
assert sim.BOX == "event", "09 uses the networks of GW190728's own box; unset GWNET_BOX"
HOME = paths.RUNS
OUT = net.RESULTS / "science"
SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
N_NULL, NOISE_DRAWS, N_CLOUD = int(40_000 * SCALE), 3, int(10_000 * SCALE)
CLOUD = dict(alpha_cloud=0.12, rho_phi=1.9e7)
KEYS = ("chirp_mass", "mass_ratio", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl",
        "luminosity_distance", "theta_jn", "psi", "phase", "ra", "dec", "geocent_time")


def posterior_rows(n, seed):
    """n draws (with replacement) from scalar_env's vacuum posterior of GW190728."""
    post = bilby_posterior()[list(KEYS)].to_numpy()
    idx = np.random.default_rng(seed).integers(len(post), size=n)
    return [dict(zip(KEYS, map(float, post[i]))) for i in idx]


def bilby_posterior():
    import bilby

    return bilby.result.read_in_result(str(HOME / "outdir/gw190728_vacuum/gw190728_vacuum_result.json")).posterior


def real_noise(n, rng):
    """n combinations of real noise (n x 3 x basis), one independent segment per detector."""
    f = np.load(paths.ROOT / "data" / "noise.npz")
    return np.stack([f[f"{det}_noise"][rng.integers(len(f[f"{det}_noise"]), size=n)] for det in sim.DETECTORS],
                    axis=1)


def finite(z):
    """z without signals whose waveform failed (non-finite; see 07), printing how many."""
    ok = np.isfinite(z).all(axis=(1, 2))
    print(f"{int((~ok).sum())} of {len(z)} simulated signals non-finite, dropped", flush=True)
    return z[ok]


def scores(groups, corr, z):
    """{'<prior> <network>': ensemble-mean ln B (full prior)} for compressed data z."""
    return {f"{c} {n}": validate.logits(m, n, z).mean(0) + corr[c] for (c, n), m in groups.items()}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    corr = validate.corrections()
    groups, n_basis = validate.ensembles()
    basis = sim.load_basis(n=n_basis)
    rng = np.random.default_rng(2026)
    event_z = np.stack([V.conj().T @ sim.whiten(ifo, ifo.strain_data.frequency_domain_strain)
                        for ifo, V in zip(sim.event_ifos(), basis)])[None]
    event = {k: float(v[0]) for k, v in scores(groups, corr, event_z).items()}
    assert not validate.vetoed(event_z)[0], "the event's segment fails the loud-segment veto"

    null_sig = finite(sim.simulate(posterior_rows(N_NULL, 1), False, basis))
    null_sig = np.repeat(null_sig, NOISE_DRAWS, axis=0)
    null = scores(groups, corr, null_sig + real_noise(len(null_sig), rng)[:, :, :n_basis])
    cloud_sig = finite(sim.simulate([{**r, **CLOUD} for r in posterior_rows(N_CLOUD, 2)], True, basis))
    cloud = scores(groups, corr, cloud_sig + real_noise(len(cloud_sig), rng)[:, :, :n_basis])

    report = dict(event=event, null={}, power={}, virgo_slides={})
    for key, values in null.items():
        k = int(np.sum(values >= event[key]))
        q90, q99 = np.quantile(values, [0.9, 0.99])
        report["null"][key] = dict(realisations=len(values), median=float(np.median(values)),
                                   sd=float(np.std(values)), fap=k / len(values),
                                   fap_error=float(np.sqrt(max(k, 1)) / len(values)))
        report["power"][key] = dict(above_null_90=float(np.mean(cloud[key] >= q90)),
                                    above_null_99=float(np.mean(cloud[key] >= q99)),
                                    cloud_median=float(np.median(cloud[key])))
        fig, ax = plt.subplots(figsize=(5, 3.6))
        bins = np.linspace(min(values.min(), event[key]) - 0.5, np.quantile(cloud[key], 0.99), 80)
        ax.hist(values, bins, density=True, alpha=0.6, label="vacuum null (event posterior, real noise)")
        ax.hist(cloud[key], bins, density=True, alpha=0.4, label="cloud signals (alpha 0.12, rho 1.9e7)")
        ax.axvline(event[key], color="k", label=f"GW190728: FAP {report['null'][key]['fap']:.3f}")
        ax.set(xlabel="ln B (network)", ylabel="density", title=key)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"null_{key.replace(' ', '_')}.png", dpi=120)
        plt.close(fig)

    f = np.load(paths.ROOT / "data" / "noise.npz")
    virgo = f["V1_noise"][:, :n_basis]
    slides = np.repeat(event_z, len(virgo), axis=0)
    slides[:, 2] = virgo
    for cloud_prior in ("agnostic", "superradiance"):
        if (cloud_prior, "HLV") not in groups or (cloud_prior, "HL") not in groups:
            continue
        hl = event[f"{cloud_prior} HL"]
        rise = validate.logits(groups[cloud_prior, "HLV"], "HLV", slides).mean(0) + corr[cloud_prior] - hl
        observed = event[f"{cloud_prior} HLV"] - hl
        k = int(np.sum(rise >= observed))
        report["virgo_slides"][cloud_prior] = dict(slides=len(rise), event_rise=observed,
                                                   median_rise=float(np.median(rise)), p=k / len(rise),
                                                   p_error=float(np.sqrt(max(k, 1)) / len(rise)))
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.hist(rise, 60, alpha=0.7, label=f"{len(rise)} Virgo time slides")
        ax.axvline(observed, color="k", label=f"GW190728: p = {k / len(rise):.4f}")
        ax.set(xlabel="ln B(H1+L1+V1) - ln B(H1+L1)", ylabel="slides", title=f"Virgo rise, {cloud_prior} prior")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"virgo_slides_{cloud_prior}.png", dpi=120)
        plt.close(fig)

    (net.RESULTS / "science.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
