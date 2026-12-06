"""Week 1 toy problem: is there a known burst in white noise?

Data d: N = 64 samples of white Gaussian noise with unit variance.
Model 1 (signal): d = A s + noise, where s is a fixed sine-Gaussian template
with |s| = 1 and the amplitude has the prior A ~ Normal(0, SIGMA_A^2).
Model 0 (noise): d = noise.

Both evidences are Gaussian integrals, so the Bayes factor is exact:
    ln B = -1/2 ln(1 + SIGMA_A^2) + 1/2 SIGMA_A^2 / (1 + SIGMA_A^2) (s.d)^2
(determinant lemma and Sherman-Morrison on the covariance I + SIGMA_A^2 s s^T).

simulate() makes labelled data, exact_lnB() is the answer key, and check()
grades a network's ln B against it.  Running this file tests all three.
"""
import numpy as np

import paths

N = 64
SIGMA_A = 2.0
RMS_MAX = 0.1  # allowed RMS error of a network's ln B where |exact ln B| < 4
_t = np.arange(N)
TEMPLATE = np.exp(-0.5 * ((_t - 32) / 6) ** 2) * np.cos(2 * np.pi * 0.1 * (_t - 32))
TEMPLATE /= np.linalg.norm(TEMPLATE)


def simulate(n, rng):
    """n data vectors (float32, n x N) and labels m (1 = signal, 0 = noise), each label with probability 1/2."""
    m = rng.integers(0, 2, n)
    amp = m * SIGMA_A * rng.standard_normal(n)
    d = amp[:, None] * TEMPLATE + rng.standard_normal((n, N))
    return d.astype(np.float32), m


def exact_lnB(d):
    """Exact ln B (signal : noise) of each row of d."""
    s2 = SIGMA_A ** 2
    return -0.5 * np.log1p(s2) + 0.5 * s2 / (1 + s2) * (np.asarray(d, float) @ TEMPLATE) ** 2


def check(lnB_net, d, m, name="toy"):
    """Grade a network's ln B (numpy array, one value per row of d) on held-out data.

    PASS needs both: RMS error below RMS_MAX where |exact ln B| < 4, and calibrated
    probabilities (blind coverage: among samples given P(signal) = p, a fraction p
    are signals; chi^2 per non-empty bin below 3).  Saves results/week1/<name>.png.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    net = np.asarray(lnB_net, float).ravel()
    exact = exact_lnB(d)
    m = np.asarray(m)
    err = (net - exact)[np.abs(exact) < 4]
    rms = np.sqrt(np.mean(err ** 2))

    p = 1 / (1 + np.exp(-net))  # P(signal | d) at equal prior odds
    k = np.minimum((p * 10).astype(int), 9)  # ten bins of width 0.1
    cnt = np.bincount(k, minlength=10)
    used = cnt > 0
    pbar = np.bincount(k, weights=p, minlength=10)[used] / cnt[used]
    frac = np.bincount(k, weights=m, minlength=10)[used] / cnt[used]
    sig = np.sqrt(pbar * (1 - pbar) / cnt[used])
    chi2 = np.sum(((frac - pbar) / sig) ** 2) / used.sum()

    ok = bool(rms < RMS_MAX and chi2 < 3)
    verdict = "PASS" if ok else "FAIL"
    out = paths.ROOT / "results" / "week1" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4))
    a.axvspan(-4, 4, color="0.9", zorder=0)
    a.plot(exact[:5000], net[:5000], ".", ms=2, alpha=0.4)
    a.plot([-1.5, 12], [-1.5, 12], "k--", lw=1)
    a.set(xlabel="exact ln B", ylabel="network ln B", xlim=(-1.5, 12))
    b.errorbar(pbar, frac, yerr=sig, fmt="o")
    b.plot([0, 1], [0, 1], "k--", lw=1)
    b.set(xlabel="network P(signal)", ylabel="fraction that are signals")
    fig.suptitle(f"{name}: RMS {rms:.3f}, coverage chi2/bin {chi2:.2f}, {verdict}")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)

    print(f"{name}: {len(net)} held-out samples\n"
          f"  RMS error where |ln B| < 4: {rms:.3f} (needs < {RMS_MAX}); worst {np.abs(err).max():.2f}\n"
          f"  coverage chi2 per bin: {chi2:.2f} (needs < 3)\n"
          f"  {verdict}   figure: {out}")
    return ok


if __name__ == "__main__":
    # The formula against brute-force integration over the amplitude.
    amp = np.linspace(-30 * SIGMA_A, 30 * SIGMA_A, 400_001)
    prior = np.exp(-0.5 * (amp / SIGMA_A) ** 2) / (SIGMA_A * np.sqrt(2 * np.pi))
    d, _ = simulate(8, np.random.default_rng(0))
    for row in d.astype(float):
        z = row @ TEMPLATE
        brute = np.log(np.trapezoid(prior * np.exp(amp * z - 0.5 * amp ** 2), amp))
        assert abs(brute - exact_lnB(row)) < 1e-6, (brute, exact_lnB(row))
    # The grader passes the exact answer and fails a wrong one.
    d, m = simulate(200_000, np.random.default_rng(1))
    assert check(exact_lnB(d), d, m, name="selfcheck_exact")
    assert not check(2 * exact_lnB(d), d, m, name="selfcheck_wrong")
    print("toy.py self-check passed")
