"""Do the networks see GW190728 as bilby saw it?

Takes the maximum-likelihood sample of scalar_env's vacuum posterior (run gw190728_vacuum), makes
its signal the way 06 makes training signals, and the event's data the way 08 and 09 do, and prints
per detector: the optimal SNR before and after compression onto the basis, the matched-filter SNR
of the compressed event data with that template, and bilby's own optimal and matched-filter SNRs of
the same sample.  If the event reaches the networks intact the matched-filter SNRs agree.

From the repository root:
  python scripts/check_event_data.py
"""

import bilby
import numpy as np

import paths  # puts scalar_env on the path
import sim

KEYS = ("chirp_mass", "mass_ratio", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl",
        "luminosity_distance", "theta_jn", "psi", "phase", "ra", "dec", "geocent_time")
post = bilby.result.read_in_result(str(paths.RUNS / "outdir/gw190728_vacuum/gw190728_vacuum_result.json")).posterior
i = int(post["log_likelihood"].idxmax())
row = {k: float(post[k][i]) for k in KEYS}
basis = sim.load_basis(n=400)
sig = sim.Signals(basis=basis)
full, h = sig.whitened(row, False), sig.compressed(row, False)
z = np.stack([V.conj().T @ sim.whiten(ifo, ifo.strain_data.frequency_domain_strain)
              for ifo, V in zip(sim.event_ifos(), basis)])
print(f"maximum-likelihood sample {i}: log L {post['log_likelihood'][i]:.2f}")
for k, det in enumerate(sim.DETECTORS):
    opt = np.linalg.norm(h[k])
    mf = np.vdot(h[k], z[k]) / opt
    ref = {c: post[f"{det}_{c}"][i] for c in ("optimal_snr", "matched_filter_snr") if f"{det}_{c}" in post}
    print(f"{det}: optimal SNR {np.linalg.norm(full[k]):.2f} in band, {opt:.2f} compressed; matched-filter "
          f"SNR {mf.real:.2f} (|.| {abs(mf):.2f}); bilby {', '.join(f'{c} {v:.2f}' for c, v in ref.items())}; "
          f"noise power after subtracting the signal {np.sum(np.abs(z[k] - h[k]) ** 2) / (2 * z.shape[1]):.3f} "
          f"of white")

# The network's target is ln B over the box; it equals the full-prior ln B (after the box correction)
# only if both posteriors lie inside the box alike (GUIDE.md, Section 5).
for run in ("gw190728_vacuum", "gw190728_env", "gw190728_env_seed1", "gw190728_env_seed2",
            "gw190728_env_rho_max2e8", "gw190728_env_sr_eq9_taud1e6_rho2e8",
            "gw190728_vacuum_hlv", "gw190728_env_hlv"):
    p = bilby.result.read_in_result(str(paths.RUNS / f"outdir/{run}/{run}_result.json")).posterior
    ra, dec, t, mc, dl = (p[k].to_numpy() for k in ("ra", "dec", "geocent_time", "chirp_mass", "luminosity_distance"))
    h1 = t + sim.h1_delay(ra, dec, t)
    lag = t + sim.h1_delay(ra, dec, t, "L1") - h1
    inside = ((np.abs(h1 - sim.T_H1) <= sim.BOX_H1_TIME) & (lag >= sim.BOX_L1_DELAY[0]) & (lag <= sim.BOX_L1_DELAY[1])
              & (mc >= sim.BOX_CHIRP_MASS[0]) & (mc <= sim.BOX_CHIRP_MASS[1])
              & (dl >= sim.BOX_DISTANCE[0]) & (dl <= sim.BOX_DISTANCE[1]))
    print(f"{run}: P(box | d) = {inside.mean():.4f} of {len(inside)} samples")
