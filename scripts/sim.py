"""Simulator for the GW190728 evidence network: real noise, priors, signals, compression.

Settings come from scalar_env, so this pipeline treats data the way
the nested-sampling analysis did: 8-s segments at 4096 Hz, 20-1024 Hz, a 0.2-s Tukey
taper, and a median-Welch PSD from the 512 s before each segment.

Whitening convention: a frequency series is divided by bilby's ASD (which carries the
taper's power correction) and multiplied by sqrt(4/T).  White noise then has unit
variance in the real and the imaginary part of every bin, and the log likelihood
ratio of a signal w_h in data w_d is Re(w_d . conj(w_h)) - |w_h|^2 / 2.  The SVD basis
(orthonormal columns) keeps this: compressed noise is unit-variance white noise too.
"""
import logging
import os

import bilby
import numpy as np

import paths
from scalar_env import data as sd

logging.getLogger("bilby").setLevel(logging.WARNING)  # after bilby's import, which sets INFO

EVENT_GPS = sd.EVENTS["GW190728_064510"]["gps"]
DURATION = sd.EVENTS["GW190728_064510"]["duration"]
EVENT_START = EVENT_GPS + 2.0 - DURATION  # the event's analysis segment
DETECTORS = ("H1", "L1", "V1")
RHO_MAX, TAU_D = 2e8, 1e6  # scalar_env's agnostic box and superradiance tau_d
# Training box: scalar_env's prior, truncated where no GW190728-like likelihood reaches.
# ln B over the full prior is ln B in the box plus box_correction() (see there).
BOX_CHIRP_MASS = (9.0, 11.8)  # detector frame; event 9.95-10.84, injections 9.0-11.6
BOX_DISTANCE = (100.0, 2000.0)  # Mpc; event posterior ends at 1560
# Time: the box is on the H1 arrival time, which the data pin to a millisecond.  Every
# scalar_env posterior of GW190728 puts it at EVENT_GPS + 32.5 ms (0.1-99.9%: +30.2 to +34.1
# ms); the geocentre time slides with the sky along the two-detector ring (modes at +12 and
# +48 ms), so it is set from the H1 time and the sky.  A first version boxed the geocentre
# time at EVENT_GPS +- 10 ms, which GW190728 is not in (GUIDE.md, Section 5).  The box was
# +-5 ms, then +-2.5 ms (30.0-35.0 ms, still around every posterior): the less time the
# signals spread over, the less the network has to learn.
T_H1 = EVENT_GPS + 0.0325
BOX_H1_TIME = 0.0025  # s either side of T_H1
# Sky: with two detectors the data fix the sky mainly through the L1 - H1 arrival delay, which
# the prior spreads over +-10 ms.  In every two- and three-detector scalar_env posterior of
# GW190728 (55 runs) it lies in -5.5 to -3.3 ms (0.1-99.9%), so signals are drawn only with a
# delay in this window: a sixth of the sky, the part GW190728-like data can come from.
# scalar_env's 60 injections all sit at ra 5.0, dec 0.3 (delay +0.4 to +0.8 ms; their posteriors
# -1.05 to +2.76 ms, scripts/check_injection_box.py), outside this window, so 08 compares them
# with twin networks trained the same way in a window around them: GWNET_BOX=injections in the
# environment of 06, 07 and 08 selects it and gives data, models and results their own folders.
SKY_BOXES = {"event": (-0.0060, -0.0025), "injections": (-0.0012, 0.0029)}
BOX = os.environ.get("GWNET_BOX", "event")
BOX_L1_DELAY = SKY_BOXES[BOX]  # s, L1 arrival minus H1 arrival
SUFFIX = "" if BOX == "event" else f"_{BOX}"
# Loud set: extra signals from the same boxed prior cut to distances below this, so that
# signals as loud as GW190728 are not rare in training; 07 weights them back to the prior.
LOUD_DISTANCE = 1100.0  # Mpc
RAW = paths.ROOT / "data" / "raw"
NORM = np.sqrt(4.0 / DURATION)


# ---------------------------------------------------------------- real noise
def raw_files(det):
    """(gps_start, path) of the downloaded GWOSC files of one detector, in time order."""
    out = []
    for f in RAW.glob(f"{det[0]}-{det}_GWOSC_O3a_4KHZ_R1-*-4096.hdf5"):
        out.append((int(f.name.split("-")[-2]), f))
    return sorted(out)


class Strain:
    """One detector's downloaded strain and per-second data-quality flags, held in memory.

    span=(start, end) loads only the files that overlap it.  Files GWOSC does not have
    (the detector was off) leave NaN strain and bad seconds.
    """

    def __init__(self, det, span=None):
        import h5py

        files = [(t, f) for t, f in raw_files(det)
                 if span is None or (t < span[1] and t + 4096 > span[0])]
        self.t0 = files[0][0]
        n_files = (files[-1][0] - self.t0) // 4096 + 1
        self.det, self.fs = det, sd.SAMPLE_RATE
        self.strain = np.full(n_files * 4096 * self.fs, np.nan)
        self.good = np.zeros(n_files * 4096, bool)
        for t, f in files:
            k = (t - self.t0) // 4096
            with h5py.File(f, "r") as h:
                self.strain[k * 4096 * self.fs:(k + 1) * 4096 * self.fs] = h["strain/Strain"][()]
                dq = h["quality/simple/DQmask"][()]
                dq_names = [n.decode() for n in h["quality/simple/DQShortnames"][()]]
                inj = h["quality/injections/Injmask"][()]
                inj_names = [n.decode() for n in h["quality/injections/InjShortnames"][()]]
            # Good second: data present, CBC category-1 passed, no transient hardware injection.
            # LIGO's continuous-wave injections run all the time (NO_CW_HW_INJ is never set):
            # weak, steady signals that CBC analyses ignore, and so do we.
            ok = np.ones(len(dq), bool)
            for bit in ("DATA", "CBC_CAT1"):
                ok &= (dq >> dq_names.index(bit)) & 1 == 1
            for name in ("NO_CBC_HW_INJ", "NO_BURST_HW_INJ", "NO_DETCHAR_HW_INJ"):
                ok &= (inj >> inj_names.index(name)) & 1 == 1
            self.good[k * 4096:(k + 1) * 4096] = ok

    def usable(self, start):
        """True if the segment at `start` and its PSD stretch are all good seconds."""
        a = int(np.floor(start - sd.PSD_DURATION - self.t0))
        b = int(np.ceil(start + DURATION - self.t0))
        return a >= 0 and b <= len(self.good) and bool(self.good[a:b].all())

    def series(self, start, end):
        from gwpy.timeseries import TimeSeries

        i = int(round((start - self.t0) * self.fs))
        j = i + int(round((end - start) * self.fs))
        return TimeSeries(self.strain[i:j], t0=start, sample_rate=self.fs, name=f"{self.det}:GWOSC-STRAIN")

    def ifo(self, start):
        """bilby interferometer of the segment at `start`, as scalar_env.data.fetch_off_source_noise makes it."""
        import bilby

        ifo = bilby.gw.detector.get_empty_interferometer(self.det)
        ifo.minimum_frequency, ifo.maximum_frequency = sd.F_LOW, sd.F_HIGH
        ifo.strain_data.set_from_gwpy_timeseries(self.series(start, start + DURATION))
        ifo.strain_data.roll_off = sd.ROLL_OFF
        psd = self.series(start - sd.PSD_DURATION, start).psd(fftlength=4, overlap=2, method="median")
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
            frequency_array=psd.frequencies.value, psd_array=psd.value)
        return ifo


def whiten(ifo, fd):
    """In-band part of a frequency series, whitened with the interferometer's own ASD."""
    m = ifo.frequency_mask
    return fd[m] / ifo.amplitude_spectral_density_array[m] * NORM


def event_ifos(detectors=DETECTORS):
    """The event's own analysis segment in each detector."""
    span = (EVENT_START - sd.PSD_DURATION, EVENT_START + DURATION)
    return [Strain(det, span).ifo(EVENT_START) for det in detectors]


# ---------------------------------------------------------------- priors
def prior(model, box=True, loud=False):
    """scalar_env's prior of `model` ('vacuum', 'agnostic', 'superradiance'), optionally cut to the
    box; loud=True also cuts the distance to below LOUD_DISTANCE (same shape, narrower range)."""
    import bilby
    from scalar_env import priors as sp

    if model == "vacuum":
        p = sp.vacuum_priors(EVENT_GPS)
    else:
        p = sp.environmental_priors(EVENT_GPS, rho_max_gcm3=RHO_MAX,
                                    superradiance_tau_d_yr=TAU_D if model == "superradiance" else None)
    if box:  # same shapes, narrower ranges
        p["chirp_mass"] = bilby.gw.prior.UniformInComponentsChirpMass(*BOX_CHIRP_MASS, name="chirp_mass")
        p["luminosity_distance"] = bilby.gw.prior.UniformSourceFrame(
            BOX_DISTANCE[0], LOUD_DISTANCE if loud else BOX_DISTANCE[1], name="luminosity_distance")
        p["H1_time"] = bilby.core.prior.Uniform(T_H1 - BOX_H1_TIME, T_H1 + BOX_H1_TIME, name="H1_time")
        del p["geocent_time"]  # draw() sets it from H1_time and the sky
    return p


def box_fraction(model, n=4_000_000):
    """Prior probability of the box's chirp-mass range under the model's full prior.

    Distance, time and sky have the same prior in every model and no constraint involves
    them, so their box fractions cancel in box_correction; only chirp mass is counted.
    """
    s = prior(model, box=False).sample(n)
    return np.mean((s["chirp_mass"] >= BOX_CHIRP_MASS[0]) & (s["chirp_mass"] <= BOX_CHIRP_MASS[1]))


def box_correction(model, n=4_000_000):
    """ln B(full prior) - ln B(box) for an environmental model against vacuum.

    If a likelihood lies inside the box, each evidence over the box is the full-prior
    evidence divided by that model's prior probability of the box.  The two
    probabilities differ, because the vacuum prior cuts m2 < 5 and the cloud prior
    has constraints that depend on the masses.
    """
    return np.log(box_fraction(model, n)) - np.log(box_fraction("vacuum", n))


def h1_delay(ra, dec, time, det="H1"):
    """Arrival time at H1 (or `det`) minus at the geocentre, in seconds, for each sky position."""
    ifo = bilby.gw.detector.get_empty_interferometer(det)
    return np.array([ifo.time_delay_from_geocenter(a, d, t) for a, d, t in
                     zip(np.atleast_1d(ra), np.atleast_1d(dec), np.broadcast_to(time, np.shape(np.atleast_1d(ra))))])


def loud_fraction():
    """Prior probability, in the box, of a distance below LOUD_DISTANCE: the same in every model,
    since the distance prior is shared and no constraint involves it."""
    return float(prior("vacuum")["luminosity_distance"].cdf(LOUD_DISTANCE))


def draw(model, n, seed, loud=False):
    """n parameter dicts from the boxed prior of `model`, reproducibly.  The prior's time is
    uniform in the geocentre time over a wide range, so within the box the H1 arrival time is
    uniform and independent of the sky: draw it, then geocent_time = H1 time - H1 delay.  Sky
    positions outside BOX_L1_DELAY are rejected, which leaves the prior restricted to the box."""
    bilby.core.utils.random.seed(seed)
    p = prior(model, loud=loud)
    parts, got = [], 0
    while got < n:
        s = p.sample(7 * (n - got) + 50)  # about a sixth (event box) or a fifth is kept
        t = s.pop("H1_time")
        dh = h1_delay(s["ra"], s["dec"], t)
        lag = h1_delay(s["ra"], s["dec"], t, "L1") - dh
        keep = (lag >= BOX_L1_DELAY[0]) & (lag <= BOX_L1_DELAY[1])
        s = {k: np.asarray(v)[keep] for k, v in s.items()}
        s["geocent_time"] = (t - dh)[keep]
        parts.append(s)
        got += int(keep.sum())
    s = {k: np.concatenate([q[k] for q in parts])[:n] for k in parts[0]}
    return [dict(zip(s, vals)) for vals in zip(*s.values())]


# ---------------------------------------------------------------- signals
class Signals:
    """Whitened (and, given a basis, compressed) detector signals at the event's time and geometry.

    Signals are whitened with the event's own PSDs; noise segments are whitened with
    theirs, so the two match exactly at the event and to the PSD drift elsewhere.
    """

    def __init__(self, detectors=DETECTORS, basis=None):
        from scalar_env import injections

        self.wfg = {env: injections.waveform_generator(environment=env, duration=DURATION)
                    for env in (False, True)}
        self.ref = event_ifos(detectors)
        self.asd = [ifo.amplitude_spectral_density_array[ifo.frequency_mask] for ifo in self.ref]
        self.basis = basis
        # V^H once: forming it per call copied the 26-MB basis for every signal
        self.proj = None if basis is None else [np.ascontiguousarray(V.conj().T) for V in basis]

    def whitened(self, params, env):
        pols = self.wfg[env].frequency_domain_strain(params)
        return [ifo.get_detector_response(pols, params)[ifo.frequency_mask] / asd * NORM
                for ifo, asd in zip(self.ref, self.asd)]

    def compressed(self, params, env):
        return np.stack([P @ w.astype(np.complex64) for P, w in zip(self.proj, self.whitened(params, env))])


# ---------------------------------------------------------------- compression
def svd_basis(W, n, oversample=64, power_iters=3, seed=0):
    """Orthonormal basis (bins x n) for the signals in the rows of W (samples x bins).

    The top-n left singular vectors of A = W^T, whose columns are the signals, so that a
    signal s is compressed as V^H s.  (The columns of W^H would span the complex
    conjugates of the signals instead: nearly orthogonal to every chirp.)
    Randomised SVD (Halko, Martinsson & Tropp 2011): a random sketch of A's range,
    sharpened by power iterations, then an exact SVD of the small projected matrix.
    """
    A = W.T
    rng = np.random.default_rng(seed)
    k = n + oversample
    omega = (rng.standard_normal((A.shape[1], k)) + 1j * rng.standard_normal((A.shape[1], k))).astype(W.dtype)
    Q = np.linalg.qr(A @ omega)[0]
    for _ in range(power_iters):
        Q = np.linalg.qr(A @ (A.conj().T @ Q))[0]
    ub = np.linalg.svd(Q.conj().T @ A, full_matrices=False)[0]
    return (Q @ ub)[:, :n]


BASIS_FILE = paths.ROOT / "data" / "basis.npz"


def load_basis(path=BASIS_FILE, n=None):
    with np.load(path) as f:
        return [f[det][:, :n] for det in DETECTORS]


# ---------------------------------------------------------------- parallel generation
_WORKER = {}  # set before the pool forks, so workers share it instead of each loading it


def _chunk(job):
    model, n, seed, loud = job
    sig = _WORKER["signals"]
    env = model != "vacuum"
    rows = draw(model, n, seed, loud)
    make = sig.compressed if sig.basis is not None else sig.whitened
    return np.array([make(p, env) for p in rows], dtype=np.complex64), rows


def generate(model, n, seed, basis=None, workers=10, chunk=250, detectors=DETECTORS, loud=False):
    """n signals of `model` from the boxed prior (loud: cut to distances below LOUD_DISTANCE):
    (array, parameter dicts).

    Whitened in-band signals (n x detectors x bins) without a basis, compressed ones
    (n x detectors x basis size) with it.  Chunk k is seeded with seed * 100003 + k,
    so a run is reproducible for a fixed chunk size.
    """
    import multiprocessing as mp

    _WORKER["signals"] = Signals(detectors, basis)
    jobs = [(model, min(chunk, n - i), seed * 100_003 + k, loud) for k, i in enumerate(range(0, n, chunk))]
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(_chunk, jobs)
    return np.concatenate([a for a, _ in parts]), [p for _, rows in parts for p in rows]


def _rows_chunk(job):
    rows, env = job
    sig = _WORKER["signals"]
    return np.array([sig.compressed(p, env) for p in rows], dtype=np.complex64)


def simulate(rows, env, basis, workers=10, chunk=250, detectors=DETECTORS):
    """Compressed signals (len(rows) x detectors x basis size) for given parameter dicts."""
    import multiprocessing as mp

    _WORKER["signals"] = Signals(detectors, basis)
    jobs = [(rows[i:i + chunk], env) for i in range(0, len(rows), chunk)]
    with mp.get_context("fork").Pool(workers) as pool:
        return np.concatenate(pool.map(_rows_chunk, jobs))


# ---------------------------------------------------------------- scalar_env's injections
def injection_start(index):
    """Noise segment of injection `index` in scalar_env.injections.inject_into_noise."""
    return EVENT_GPS + 384 + index * (DURATION + 8)


def injection_data(index, params, strains, signals, basis):
    """Compressed data of a scalar_env injection, rebuilt as inject_into_noise builds it (the
    same off-source segment and Welch PSD, the signal injected at the segment's trigger,
    start + 6 s, the vacuum or cloud model chosen by the presence of rho_phi), then shifted in
    time, noise and signal together, so that the signal reaches H1 when GW190728 did relative
    to its segment.  The shift is a phase ramp on the whole frequency series: it moves the
    likelihood with the data, so the exact ln B (scalar_env's time prior is +-0.1 s) is
    unchanged, and it puts the injection inside the training box."""
    start = injection_start(index)
    p = {**params, "geocent_time": start + DURATION - 2.0}
    pols = signals.wfg["rho_phi" in params].frequency_domain_strain(p)
    shift = (T_H1 - EVENT_START) - (p["geocent_time"] + h1_delay(p["ra"], p["dec"], p["geocent_time"])[0] - start)
    out = []
    for strain, V in zip(strains, basis):
        ifo = strain.ifo(start)
        fd = ifo.strain_data.frequency_domain_strain + ifo.get_detector_response(pols, p)
        out.append(V.conj().T @ whiten(ifo, fd * np.exp(-2j * np.pi * ifo.frequency_array * shift)))
    return np.stack(out)
