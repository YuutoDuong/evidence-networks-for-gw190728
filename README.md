# Evidence networks for a scalar-cloud test of GW190728

This project trains evidence networks for the binary black hole GW190728. An evidence network is a classifier whose output, at the optimum of its training loss, is the log Bayes factor ln B between two models: here, a binary inside a cloud of an ultralight scalar field against a binary in vacuum. Once trained, a network returns ln B in milliseconds, where one nested-sampling run takes hours. That buys the event's backgrounds: 120,000 vacuum realisations drawn from its posterior in real LIGO–Virgo noise, and 4,120 Virgo time slides, where nested sampling had allowed 15 matched injections.

The physics, priors, noise handling and exact Bayes factors come from an independent nested-sampling reanalysis of the event, [reanalysis-for-gw190728](https://github.com/YuutoDuong/reanalysis-for-gw190728), whose package `scalar_env` this code imports.

## Results

All numbers are from `results/` and are for version 2 of the networks; version 1 is in `results/v1/`.

**Accuracy against exact Bayes factors.** On 48 injections into real noise whose ln B is known from nested sampling (twin networks, agnostic prior, H1+L1, mean of three seeds):

| | Version 1 (whole templates) | Version 2 (six-band templates) |
|---|---|---|
| slope of network ln B against exact | 0.25 ± 0.05 | 0.44 ± 0.06 |
| correlation | 0.56 | 0.75 |
| vacuum injections: median offset, RMS | +0.06, 1.62 | −0.10, 1.45 |
| cloud injections: median offset, RMS | −3.66, 4.86 | −3.35, 3.90 |

The networks are calibrated (blind coverage within about 0.03 in probability, in Gaussian and in real noise) and reproducible (three seeds agree to about 0.12 in ln B), but still coarse: they follow the exact ln B at less than half its rate.

**GW190728.** Network ln B is the mean ± spread of three seeds. The false-alarm probability (FAP) comes from 120,000 vacuum realisations drawn from the event's posterior in real noise. Power is the fraction of clouds like those of the reanalysis' injection campaign (α = 0.12, ρ = 1.9×10⁷ g cm⁻³), at the event's parameters, above the null's 99% point.

| Networks | ln B, network | ln B, nested sampling | FAP | Power at 99% |
|---|---|---|---|---|
| agnostic, H1+L1 | −4.20 ± 0.54 | −0.60 ± 0.23 | 0.60 | 0.40 |
| agnostic, H1+L1+V1 | −3.66 ± 0.43 | +0.49 ± 0.25 | 0.37 | 0.30 |
| superradiance, H1+L1 | −0.75 ± 0.41 | +0.64 ± 0.23 | 0.080 | 0.63 |
| superradiance, H1+L1+V1 | −0.52 ± 0.45 | not run | 0.054 | 0.62 |

None of the four statistics finds GW190728 unusual: the smallest FAP is 0.054, before a trials factor of up to four for having tried four statistics. The rise of ln B when Virgo is added is typical of 4,120 Virgo time slides (p = 0.14 and 0.34). The networks give the event much less than nested sampling does, and they do the same for the vacuum injections with the highest exact ln B, so whatever raises those exact values, the networks do not read as a cloud. The p-values are valid either way, because the event and its null pass through the same network. Version 2 is the sharper test: it puts clouds above the null's 99% point 30–63% of the time, against 16–55% for version 1.

## How it works

- **Simulation.** For each model (vacuum, and clouds under an agnostic and a superradiance prior), 300,000 signals from the reanalysis' priors restricted to a box around GW190728: detector-frame chirp mass 9.0–11.8 M☉, distance 100–2000 Mpc, H1 arrival time within ±2.5 ms of the event's, and an L1−H1 arrival delay of −6.0 to −2.5 ms. Another 100,000 per model below 1100 Mpc give the networks more signals as loud as the event, and the loss weights them back to the prior. Waveforms are IMRPhenomXPHM with the cloud's dephasing, whitened with the event's noise spectra and compressed onto 400 SVD basis vectors per detector.
- **Network.** 512 complex templates, started from simulated signals and cut into six frequency bands, feed a residual multilayer perceptron. For each template the network sees the matched-filter output and the relative phases of the bands, which a cloud's low-frequency dephasing changes.
- **Training.** Binary cross-entropy on equal numbers of vacuum and cloud signals, each given fresh Gaussian noise every time it is used (a network trained on 3.5 hours of real noise memorised it), 60 epochs, three seeds per network, about 20 minutes per network on a laptop GPU.
- **Validation.** Blind coverage tests in Gaussian and in real noise, the spread between seeds, and comparison with exact nested-sampling ln B values for 48 injections into real noise. The injections lie in another part of the sky, so that comparison uses twin networks trained the same way in a sky window around them.
- **Use.** The event's ln B; its null distribution from vacuum signals drawn from its own posterior, each in three draws of real noise; the rise of ln B with Virgo against Virgo time slides; and the detection power for clouds at the event's parameters.

The network's ln B over the full prior is its logit plus two constants, the box correction and the reanalysis' mass-cut offset (`results/corrections.json`). The box correction holds for data whose posteriors lie inside the box, which `scripts/check_event_data.py` and `scripts/check_injection_box.py` check.

## Layout

```
scripts/   the pipeline (00-09), its modules (sim.py, net.py, paths.py, toy.py) and the checks (check_*.py)
docs/      REPORT_training.md, the training report
results/   validation and science results (JSON) and figures; v1/ holds the first version of the networks, trials/ the trials
logs/      the run logs that every number in the documents comes from
```

## Requirements

Linux, or WSL2 on Windows (LALSuite has no native Windows build), and an NVIDIA GPU with at least 4 GB for training. Install the packages with

```
pip install -r requirements.txt
```

and clone [reanalysis-for-gw190728](https://github.com/YuutoDuong/reanalysis-for-gw190728) next to this repository, or point the environment variable `SCALAR_ENV` at it. The networks were trained with Python 3.14.4, PyTorch 2.13 with CUDA 13.0, and an RTX 3050 Laptop GPU (4 GB).

## Data

- **Strain** of H1, L1 and V1, six hours either side of the event (3.5 GB), is downloaded from the [Gravitational Wave Open Science Center](https://gwosc.org) by `scripts/03_download_strain.py`.
- **Posteriors and exact Bayes factors** of GW190728 and of the injections come from the reanalysis. `08`, `09` and the checks read its bilby result files (`outdir/<label>/`) and the `*.json` files its scripts write, in the folder named by the environment variable `RUNS`. The reanalysis repository's `results/` folder has those JSON files and the GW190728 posteriors (as CSV); the injection posteriors need its own runs. Every number derived from them is already in this repository's `results/` (`corrections.json`, `injection_box_probability.json`, `validation*.json`).
- **Trained networks** of version 2 (12 for the event, 6 twins) and the SVD basis they read, `data/basis.npz`, are in `networks_v2.zip` (932 MB), which is attached to this repository's release. Unzipped in the repository root, they land in `models/` and `data/`, where the scripts look for them. Use this basis, not one rebuilt by `04_build_basis.py`: the networks see data only through it, and a rebuilt basis need not match it, since each SVD vector is defined only up to a phase.
- **Simulations and compressed noise** are not in the repository (about 13 GB); the scripts below rebuild them.

## Running

From the repository root, in order (times on a 6-core laptop with an RTX 3050):

```bash
python scripts/03_download_strain.py                                    # 3.5 GB from GWOSC
OMP_NUM_THREADS=1 python scripts/04_build_basis.py                      # ~10 min
OMP_NUM_THREADS=1 python scripts/05_prepare_noise.py 400                # ~3 min
OMP_NUM_THREADS=1 python scripts/06_make_training_set.py 300000 400 main   # ~2 h, resumable
OMP_NUM_THREADS=1 python scripts/06_make_training_set.py 100000 400 loud   # ~40 min
bash scripts/train_all.sh 60                                            # 12 networks, ~4 h
python scripts/check_event_data.py                                      # the event's data path and P(box | d)
python scripts/08_validate.py                                           # calibration and GW190728
OMP_NUM_THREADS=1 python scripts/09_science.py                          # null, Virgo slides, power
# twin networks for the comparison with exact ln B on the injections
python scripts/check_injection_box.py
export GWNET_BOX=injections
OMP_NUM_THREADS=1 python scripts/06_make_training_set.py 300000 400 main vacuum agnostic
OMP_NUM_THREADS=1 python scripts/06_make_training_set.py 100000 400 loud vacuum agnostic
bash scripts/train_all.sh 60 agnostic                                   # 6 networks, ~2 h
python scripts/08_validate.py
```

With `networks_v2.zip` unzipped, skip `04_build_basis.py`, the two `loud` sets and both `train_all.sh` lines. Besides the reanalysis' result files, `check_event_data.py` and `09_science.py` then need only `03` and `05`. `08_validate.py` also needs the main sets of `06` in full, because it tests calibration on their last 5%, the signals the training held out.

`scripts/00`–`02` are a toy problem with an exact answer, for learning the method. 
## License

MIT; see `LICENSE`.

## Acknowledgements

This research has made use of data or software obtained from the Gravitational Wave Open Science Center (gwosc.org), a service of the LIGO Scientific Collaboration, the Virgo Collaboration, and KAGRA. The method is that of Jeffrey & Wandelt, *Evidence Networks* ([arXiv:2305.11241](https://arxiv.org/abs/2305.11241)). The code uses PyTorch, bilby, LALSuite, GWpy, NumPy, SciPy, h5py and Matplotlib.
