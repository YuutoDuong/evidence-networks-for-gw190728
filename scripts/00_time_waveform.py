"""Time one GW190728-like waveform call (vacuum and scalar cloud) on one thread.

From the repository root:
  OMP_NUM_THREADS=1 python scripts/00_time_waveform.py

Writes results/waveform_timing.txt.  First run (2026-12-05): vacuum 22.6 ms,
cloud 26.2 ms, so 10^6 training signals cost about 7 CPU-hours.
"""
import time

import paths  # before scalar_env: puts scalar_env on the import path
from scalar_env import data, injections

p = dict(injections.FIDUCIAL_INJECTION)
p["mass_1"] *= 1.17  # roughly the detector frame at 870 Mpc
p["mass_2"] *= 1.17

lines = []
for env in (False, True):
    wfg = injections.waveform_generator(environment=env, duration=8)
    q = dict(p)
    if env:
        q.update(alpha_cloud=0.11, rho_phi=2e7)
    wfg.frequency_domain_strain(q)  # warm-up
    n = 20
    t0 = time.perf_counter()
    for i in range(n):
        q["phase"] = 2.0 + 0.01 * i  # defeats bilby's last-call cache
        wfg.frequency_domain_strain(q)
    dt = (time.perf_counter() - t0) / n
    lines.append(f"{'cloud' if env else 'vacuum'}: {dt * 1e3:.1f} ms per waveform | "
                 f"fs={data.SAMPLE_RATE} f_low={data.F_LOW} n_freq={len(wfg.frequency_array)}")

print("\n".join(lines))
(paths.ROOT / "results" / "waveform_timing.txt").write_text("\n".join(lines) + "\n")
