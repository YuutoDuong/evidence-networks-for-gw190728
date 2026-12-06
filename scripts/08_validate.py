"""Check the trained evidence networks three ways.

1. Calibration: blind coverage on held-out simulations (the validation signals), in
   Gaussian noise (what the networks trained on) and in real noise (never seen in
   training): among samples given P(cloud) = p, a fraction p must be clouds.
2. Precision: the spread between networks trained with different seeds.
3. Accuracy: against exact nested-sampling ln B values, with the data rebuilt exactly:
   scalar_env's redshifted injection campaigns (script 30's exact likelihood, mass-cut
   offset included; 50 vacuum and 10 cloud signals; H1+L1 and H1+L1+V1) and GW190728.
A network's ln B over the full prior = ensemble-mean logit + box correction + mass-cut
offset (both in results/corrections.json).
Each network is compared only with data inside its box: GW190728 for the networks of the
event box, the injections for the twin networks of the injections box (GWNET_BOX=injections,
sim.py), which sit in another part of the sky.  The injections' exact ln B is restricted to
the box with their posteriors (check_injection_box.py, run first), and only injections whose
posteriors lie at least half inside the box count.
Writes results/validation.json (validation_injections.json) and figures in results/validation/
(validation_injections/).

From the repository root:
  python scripts/08_validate.py
  GWNET_BOX=injections python scripts/08_validate.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import net  # noqa: E402
import paths  # noqa: E402
import sim  # noqa: E402

HOME = paths.RUNS  # scalar_env's result files
OUT = net.RESULTS / f"validation{sim.SUFFIX}"
DEVICE = "cuda"
NETWORK_NAME = {"HL": "H1+L1", "HLV": "H1+L1+V1"}
GLITCH = "inj028"  # scalar_env: an unvetoed glitch, ln B = +295 for a vacuum signal
# GW190728's exact ln B (reweighted_lnb.json, mass-cut offset included); H1+L1 agnostic is
# the mean of the four runs scalar_env quotes it as (script 30's BASE).
EVENT_LABELS = {("agnostic", "HL"): ["gw190728_env", "gw190728_env_seed1", "gw190728_env_seed2",
                                     "gw190728_env_rho_max2e8"],
                ("agnostic", "HLV"): ["gw190728_env_hlv"],
                ("superradiance", "HL"): ["gw190728_env_sr_eq9_taud1e6_rho2e8"]}


def corrections():
    """Per cloud prior: ln B(full prior, as scalar_env reports it) - logit.  Cached."""
    path = paths.ROOT / "results" / "corrections.json"
    if path.exists():
        return json.loads(path.read_text())
    from scalar_env.inference import mass_cut_offset

    out = dict(mass_cut_offset=float(mass_cut_offset()))
    for cloud in ("agnostic", "superradiance"):
        out[f"box_{cloud}"] = float(sim.box_correction(cloud))
        out[cloud] = out[f"box_{cloud}"] + out["mass_cut_offset"]
    path.write_text(json.dumps(out, indent=1))
    return out


def ensembles():
    """{(cloud prior, network): [trained networks]}, and the basis size they use."""
    groups, sizes = {}, set()
    for path in sorted(net.MODELS.glob("*.pt")):
        model, cfg = net.load(path, DEVICE)
        groups.setdefault((cfg["cloud"], cfg["network"]), []).append(model)
        sizes.add(cfg["n_basis"])
    assert len(sizes) == 1, f"networks trained on different basis sizes: {sizes}"
    return groups, sizes.pop()


def logits(models, network, z):
    """Logits (networks x samples) for compressed data z (samples x 3 x n complex)."""
    z = z[:, list(net.NETWORKS[network])]
    x = torch.from_numpy(np.ascontiguousarray(np.stack([z.real, z.imag], -1))).float()
    with torch.no_grad():
        return np.array([torch.cat([m(x[a:a + 8192].to(DEVICE)) for a in range(0, len(x), 8192)]).cpu().numpy()
                         for m in models])


def calibration(groups):
    vac = np.load(net.SIM / "vacuum.npy", mmap_mode="r")
    report = {}
    for (cloud, network), models in groups.items():
        cld = np.load(net.SIM / f"{cloud}.npy", mmap_mode="r")
        n = min(len(vac), len(cld))
        n_val, dets = n // 20, list(net.NETWORKS[network])
        x = torch.from_numpy(np.concatenate([np.asarray(vac[n - n_val:n][:, dets]),
                                             np.asarray(cld[n - n_val:n][:, dets])])).float()
        labels = np.r_[np.zeros(n_val), np.ones(n_val)]
        row = dict(networks=len(models), validation_samples=len(labels))
        fig, ax = plt.subplots(figsize=(4.5, 4))
        for noise, pools in (("gaussian", None), ("real", net.noise_pools(dets, "all", x.shape[2], DEVICE))):
            gen = torch.Generator(device=DEVICE).manual_seed(777)
            out, excess = [], []
            with torch.no_grad():
                for a in range(0, len(x), 8192):
                    xb = net.add_noise(x[a:a + 8192].to(DEVICE), pools, gen)
                    out.append(torch.stack([m(xb) for m in models]).cpu().numpy())
                    excess.append((xb.square().sum((1, 2, 3)) - xb[0].numel()).cpu().numpy())
            lg = np.concatenate(out, axis=1)
            mean = lg.mean(0)
            pbar, frac, err, cnt, chi2 = net.coverage(mean, labels)
            # The same test on loud data alone (power above the noise's > 100, about SNR > 10, where the
            # event lives).  Selected on the data, not on the true signal, so the test stays valid there.
            loud = np.concatenate(excess) > 100
            core = np.abs(mean) < 5
            spread = lg.std(0)[core] if len(models) > 1 else np.zeros(core.sum())
            row[noise] = dict(coverage_chi2_per_bin=chi2, loud_samples=int(loud.sum()),
                              loud_coverage_chi2_per_bin=net.coverage(mean[loud], labels[loud])[4],
                              seed_spread_median=float(np.median(spread)), seed_spread_90=float(np.quantile(spread, 0.9)))
            ax.errorbar(pbar, frac, yerr=err, fmt="o" if noise == "gaussian" else "s", ms=4,
                        label=f"{noise} noise: chi2/bin {chi2:.2f}")
        report[f"{cloud} {network}"] = row
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(xlabel="network P(cloud)", ylabel="fraction that are clouds", title=f"{cloud} {network}")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"coverage_{cloud}_{network}.png", dpi=120)
        plt.close(fig)
    return report


def injection_comparison(groups, n_basis, corr):
    exact = {"vacuum": json.loads((HOME / "injection_virgo_det.json").read_text()),
             "cloud": json.loads((HOME / "injection_virgo_det_cloud.json").read_text())}
    params = {"vacuum": json.loads((HOME / "injection_lnb_det.json").read_text()),
              "cloud": json.loads((HOME / "injection_lnb_det_cloud.json").read_text())}
    basis = sim.load_basis(n=n_basis)
    span = (sim.injection_start(0) - 600, sim.injection_start(49) + 20)
    strains = [sim.Strain(det, span) for det in sim.DETECTORS]
    signals = sim.Signals(basis=basis)
    keys = [(c, k) for c in exact for k in sorted(exact[c]) if k in params[c]]
    z = np.array([sim.injection_data(int(k[3:]), params[c][k]["parameters"], strains, signals, basis)
                  for c, k in keys])
    loud = vetoed(z)
    # Each run's posterior probability of the box (check_injection_box.py, two-detector samples, also
    # used for H1+L1+V1, whose values reweight them): the network's target is the exact ln B restricted
    # to the box, exact + ln[P_cloud(box | d) / P_vacuum(box | d)].
    p_box = json.loads((paths.ROOT / "results" / "injection_box_probability.json").read_text())
    rows = []
    for (cloud, network), models in groups.items():
        lnb = logits(models, network, z)
        mean, spread = lnb.mean(0) + corr[cloud], lnb.std(0)
        for (c, k), m, s, v in zip(keys, mean, spread, loud):
            e = exact[c][k].get(NETWORK_NAME[network], {}).get(cloud)
            if e:
                run = f"{k}_det_{'cloud_' if c == 'cloud' else ''}"
                pc = p_box.get(run + ("env_sr" if cloud == "superradiance" else "env"), {}).get("p_box", 0.0)
                pv = p_box.get(run + "vac", {}).get("p_box", 0.0)
                rows.append(dict(campaign=c, key=k, cloud=cloud, network=network, network_lnb=float(m),
                                 seed_spread=float(s), exact_lnb=e["lnb"], ess=e["ess"], vetoed=bool(v),
                                 p_box_cloud=pc, p_box_vacuum=pv,
                                 exact_lnb_box=float(e["lnb"] + np.log(pc / pv)) if min(pc, pv) > 0 else None))
    return rows


def vetoed(z):
    """True for data (samples x 3 x n) above 05's loud-segment limit in any detector.  A signal
    adds its SNR^2 (at most a few hundred here) to a power of ~800; the limits are ~1600-1760."""
    f = np.load(paths.ROOT / "data" / "noise.npz")
    limits = np.array([float(f[f"{det}_power_limit"]) for det in sim.DETECTORS])
    return np.any(np.sum(np.abs(z) ** 2, axis=2) > limits, axis=1)


def event_comparison(groups, n_basis, corr):
    basis = sim.load_basis(n=n_basis)
    z = np.stack([V.conj().T @ sim.whiten(ifo, ifo.strain_data.frequency_domain_strain)
                  for ifo, V in zip(sim.event_ifos(), basis)])[None]
    lnb = json.loads((HOME / "reweighted_lnb.json").read_text())["lnb"]
    out = {}
    for (cloud, network), models in groups.items():
        lg = logits(models, network, z)[:, 0]
        labels = EVENT_LABELS.get((cloud, network))
        out[f"{cloud} {network}"] = dict(
            network_lnb=float(lg.mean() + corr[cloud]), seed_spread=float(lg.std()),
            exact_lnb=float(np.mean([lnb[l]["exact"] for l in labels])) if labels else None,
            exact_err=float(np.mean([lnb[l]["err"] for l in labels])) if labels else None)
    return out


def usable(r):
    """Reweighting reliable (ESS >= 30) and both posteriors at least half inside the box: the quiet
    injections, whose posteriors fill the prior, test nothing about a boxed network."""
    return r["ess"] >= 30 and min(r["p_box_cloud"], r["p_box_vacuum"]) >= 0.5


def summarise(rows):
    out = {}
    for cloud, network in sorted({(r["cloud"], r["network"]) for r in rows}):
        sel = [r for r in rows if (r["cloud"], r["network"]) == (cloud, network)
               and r["key"] != GLITCH and not r["vetoed"]]
        reliable = [r for r in sel if usable(r)]
        d = np.array([r["network_lnb"] - r["exact_lnb_box"] for r in reliable])
        x = np.array([r["exact_lnb_box"] for r in reliable])
        y = np.array([r["network_lnb"] for r in reliable])
        (slope, _), cov = np.polyfit(x, y, 1, cov=True)  # 1 if the network follows the exact ln B
        row = dict(injections=len(sel), reliable=len(reliable), median_difference=float(np.median(d)),
                   rms_difference=float(np.sqrt(np.mean(d ** 2))), correlation=float(np.corrcoef(x, y)[0, 1]),
                   slope=float(slope), slope_err=float(np.sqrt(cov[0, 0])))
        for campaign in ("vacuum", "cloud"):  # the same numbers per campaign
            dc = np.array([r["network_lnb"] - r["exact_lnb_box"] for r in reliable if r["campaign"] == campaign])
            if len(dc):
                xc = np.array([r["exact_lnb_box"] for r in reliable if r["campaign"] == campaign])
                row[campaign] = dict(n=len(dc), median_difference=float(np.median(dc)),
                                     rms_difference=float(np.sqrt(np.mean(dc ** 2))),
                                     correlation=float(np.corrcoef(xc, xc + dc)[0, 1]))
        out[f"{cloud} {network}"] = row
        fig, ax = plt.subplots(figsize=(4.5, 4.2))
        for campaign, marker in (("vacuum", "o"), ("cloud", "s")):
            for ok in (True, False):
                pts = [r for r in sel if r["campaign"] == campaign and usable(r) == ok and r["exact_lnb_box"] is not None]
                if pts:
                    ax.errorbar([r["exact_lnb_box"] for r in pts], [r["network_lnb"] for r in pts],
                                yerr=[r["seed_spread"] for r in pts], fmt=marker, ms=4, mfc=None if ok else "none",
                                label=f"{campaign}{'' if ok else ', ESS < 30 or outside the box'}")
        lim = [min(x.min(), y.min()) - 1, max(x.max(), y.max()) + 1]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set(xlabel="exact ln B in the box (nested sampling)", ylabel="network ln B",
               title=f"{cloud} {network}: RMS {out[f'{cloud} {network}']['rms_difference']:.2f}")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"exact_{cloud}_{network}.png", dpi=120)
        plt.close(fig)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    corr = corrections()
    groups, n_basis = ensembles()
    report = dict(box=sim.BOX, corrections=corr, calibration=calibration(groups))
    if sim.BOX == "event":
        report["event"] = event_comparison(groups, n_basis, corr)
    else:
        rows = injection_comparison(groups, n_basis, corr)
        report.update(injections=summarise(rows), injection_rows=rows,
                      vetoed_injections=sorted({f"{r['campaign']} {r['key']}" for r in rows if r["vetoed"]}))
    (net.RESULTS / f"validation{sim.SUFFIX}.json").write_text(json.dumps(report, indent=1))
    for section in ("box", "corrections", "calibration", "injections", "event", "vetoed_injections"):
        if section in report:
            print(f"--- {section}\n{json.dumps(report[section], indent=1)}")
