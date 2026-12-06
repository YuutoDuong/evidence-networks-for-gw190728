"""Where do the posteriors of scalar_env's injections lie, compared with the twin networks' box?

All 60 injections that 08 compares with sit at one sky position (ra 5.0, dec 0.3), far from
GW190728's.  For every two-detector run of them (vacuum and cloud injections, each model;
the three-detector values reweight these same samples), prints the 0.1-99.9% range of the
L1 - H1 arrival delay and of the H1 arrival time relative to the injected one, and the
posterior probability P(box | d) of the injections box (sim.SKY_BOXES["injections"], the H1
time within sim.BOX_H1_TIME of the injected one, chirp mass and distance in the box).

Why the last: a network's logit is ln B over the box, and
  ln B(full) = logit + box correction - ln[P_cloud(box | d) / P_vacuum(box | d)],
so the last term, zero when both posteriors lie inside the box, is what separates the exact
ln B from the network's target when a posterior leaks out.  Writes the probabilities to
results/injection_box_probability.json for 08.

From the repository root:
  python scripts/check_injection_box.py
"""
import json

import numpy as np

import paths
import sim

OUT = paths.RUNS / "outdir"
KINDS = ("det_env", "det_vac", "det_env_sr", "det_cloud_env", "det_cloud_vac", "det_cloud_env_sr")
SKY = sim.SKY_BOXES["injections"]
params = {**json.loads((OUT.parent / "injection_lnb_det.json").read_text()),
          **{f"c{k}": v for k, v in json.loads((OUT.parent / "injection_lnb_det_cloud.json").read_text()).items()}}

lags, times, prob = [], [], {}
for kind in KINDS:
    for run in sorted(OUT.glob(f"inj[0-9][0-9][0-9]_{kind}")):
        key = run.name[:6]
        q = params[("c" if "cloud" in kind else "") + key]["parameters"]
        t0 = sim.injection_start(int(key[3:])) + sim.DURATION - 2.0
        true_h1 = t0 + sim.h1_delay(q["ra"], q["dec"], t0)[0]
        post = json.loads((run / f"{run.name}_result.json").read_text())["posterior"]["content"]
        ra, dec, t, mc, dl = (np.asarray(post[k]) for k in ("ra", "dec", "geocent_time", "chirp_mass", "luminosity_distance"))
        h1 = t + sim.h1_delay(ra, dec, t)
        lag = t + sim.h1_delay(ra, dec, t, "L1") - h1
        inside = ((np.abs(h1 - true_h1) <= sim.BOX_H1_TIME) & (lag >= SKY[0]) & (lag <= SKY[1])
                  & (mc >= sim.BOX_CHIRP_MASS[0]) & (mc <= sim.BOX_CHIRP_MASS[1])
                  & (dl >= sim.BOX_DISTANCE[0]) & (dl <= sim.BOX_DISTANCE[1]))
        prob[run.name] = dict(p_box=float(inside.mean()), samples=len(inside))
        lo, hi = np.quantile(lag, [0.001, 0.999]) * 1e3
        tlo, thi = np.quantile(h1 - true_h1, [0.001, 0.999]) * 1e3
        lags.append((lo, hi))
        times.append((tlo, thi))
        print(f"{run.name:24s} L1-H1 {lo:6.2f} to {hi:6.2f} ms   H1 time {tlo:6.2f} to {thi:6.2f} ms   "
              f"P(box) {inside.mean():.3f} of {len(inside)}", flush=True)
lags, times = np.array(lags), np.array(times)
print(f"all {len(lags)} runs: L1-H1 delay {lags[:, 0].min():.2f} to {lags[:, 1].max():.2f} ms, "
      f"H1 arrival {times[:, 0].min():.2f} to {times[:, 1].max():.2f} ms from the injected one")
(paths.ROOT / "results" / "injection_box_probability.json").write_text(json.dumps(prob, indent=1))
