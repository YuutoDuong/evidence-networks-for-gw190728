# Guide to the code: an evidence network for GW190728

> This guide was written for the author while the code was being built. "You" and "your" mean the author and their nested-sampling analysis of GW190728 (the reanalysis-for-gw190728 repository, whose scripts and files it names); paths such as `Q:\` and `/mnt/q/` are the author's machine, Windows with the code run under WSL. Paths in the text are relative to the repository root.

Claude wrote and ran this code on 2026-12-05 and 2026-12-06, at your request, and wrote this guide so you can learn it afterwards. Read it in order with each file open beside it. Every number quoted here comes from a script's output in `logs/` or `results/`. On 2026-12-06 you decided to publish this work only as a GitHub project; its README says that Claude wrote and ran the code. This guide and the checks in Section 8 are how you verify it yourself.

## 1. The idea in one page

Your nested-sampling analysis computes one Bayes factor per data set, at hours each. That is why the GW190728 background stopped at 15 matched injections and the Virgo test at 140–220 time slides. An evidence network turns the Bayes factor into a function you evaluate in microseconds.

The whole method rests on one line of Bayes' theorem. Simulate many data sets, half from the vacuum model and half from the cloud model, each with its parameters drawn from that model's prior. Train a classifier to tell them apart. With equal numbers of each, the best possible classifier outputs

P(cloud | d) = p(d | cloud) / [p(d | cloud) + p(d | vacuum)] = B / (1 + B),

so its logit, ln[P / (1 − P)], is ln B. Here p(d | model) is the evidence: the likelihood averaged over the model's prior, which the simulations do implicitly by drawing parameters from the prior. Binary cross-entropy is the loss whose minimum is that best classifier. So "train a classifier" and "learn ln B" are the same thing.

What the network does not do: it is not more correct than bilby. It is a fast approximation to the same number, and it is only trusted after the checks of Section 8 (calibration, agreement between independently trained networks, and agreement with your exact nested-sampling ln B on your own injections). Its strength is what speed buys: the null distribution of ln B from 10^5 realizations, and Virgo time slides by the thousand.

Two papers carry the method: Jeffrey & Wandelt, *Evidence Networks* ([2305.11241](papers/2305.11241.pdf)), and Göttel 2026 ([2610.39785](papers/2610.39785.pdf)), who used it for precession with one detector in Gaussian noise and named real noise as the important next step. This project takes that step for the environment test in H1, L1 and V1: the networks learn on Gaussian noise (Section 7 shows why), and every check, background and time slide is in real O3 noise.

## 2. Map of the folder

| File | What it does | Section |
|---|---|---|
| `scripts/paths.py` | the project root; refuses to run off Q:; puts `Q:\gw_scalar_env` on the import path; `paths.RUNS`, the WSL copy that holds your scalar_env runs and result files | 4 |
| `scripts/toy.py` | week-1 toy problem with an exact ln B, and its grader | 3 |
| `scripts/01_example_two_gaussians.py` | PyTorch, every step, on a one-dimensional problem | 3 |
| `scripts/02_toy_network.py` | the evidence network for the toy (passes) | 3 |
| `scripts/03_download_strain.py` | GWOSC strain, six hours either side of the event | 4 |
| `scripts/sim.py` | the simulator: real noise, priors, signals, compression | 4–6 |
| `scripts/04_build_basis.py` | the SVD basis that compresses each detector's data | 6 |
| `scripts/05_prepare_noise.py` | every usable real noise segment, whitened and compressed | 4 |
| `scripts/06_make_training_set.py` | the training signals of the three models | 6 |
| `scripts/06b_shift_training_set.py` | moves signals made in the first, wrong time box into the right one | 5 |
| `scripts/net.py` | the network, noise sampling, the coverage test | 7 |
| `scripts/07_train.py` | trains one network | 7 |
| `scripts/train_all.sh` | trains every network, three seeds each; `GWNET_BOX=injections` for the twins | 7 |
| `scripts/check_loud_fit.py` | a network's loss on training against held-out signals, by SNR: short of data, or of means? | 7 |
| `scripts/check_injection_box.py` | where your injections' posteriors lie, and P(box \| d) for each run | 5 |
| `scripts/08_validate.py` | calibration, seed spread, agreement with your exact ln B | 8 |
| `scripts/check_subtle_clouds.py` | can a network see clouds like your injected ones? | 8 |
| `scripts/check_event_data.py` | does GW190728 reach the networks as bilby saw it? SNRs, leftover noise, P(box \| d) | 8 |
| `scripts/09_science.py` | GW190728: ln B, matched null, Virgo slides, power | 9 |
| `tools/make_github.py` | builds `Github/`, the public copy of the project | 11 |

`GWNET_TRIAL=<name>` in the environment of `07`, `08` and `09` sends a trial's networks to `models/trials/<name>/` and its results to `results/trials/<name>/`, so a trial never overwrites the real networks. Version 1 of the networks (whole templates, Section 7) and its logs and results are kept in `models/v1/`, `logs/v1/` and `results/v1/`.

## 3. Week 1: the toy problem

`toy.py` asks whether a known burst s (a sine-Gaussian, |s| = 1) sits in 64 samples of white noise, with amplitude A ~ N(0, 2²). Both evidences are Gaussian integrals: under the signal model d ~ N(0, I + σ² s sᵀ), so with the matrix determinant lemma and Sherman–Morrison, ln B = −½ ln(1 + σ²) + ½ σ²/(1 + σ²) (s·d)². The answer depends on the data only through s·d, the matched filter, so the network must learn a projection onto the template followed by a square. The self-test at the bottom of `toy.py` checks the formula against brute-force integration over A, and checks that the grader passes the exact answer and fails a wrong one.

`01_example_two_gaussians.py` is the same idea in one dimension (exact logit 2x) and shows every PyTorch step in order: tensors, the network, the loss and optimizer, the training loop, evaluation without gradients. Its loss stops near 0.36, not zero: the two Gaussians overlap, so even the perfect answer is uncertain where they do. The loss floor is set by the problem, not by the network, so a loss never tells you whether a network is right; a comparison with the exact answer (toy) or a coverage test (real problem) does.

`02_toy_network.py` passes the grader (RMS error 0.018 in ln B, coverage χ² 1.16 per bin). Trained the way the worked example trains, on one fixed data set, the same network fails (RMS 0.43; 0.23 with five times the data). Two changes fix it. Fresh simulations at every step, because the simulator is free: the network never sees the same noise twice, so it cannot memorise it, and the statistical noise of a finite training set disappears. And a decaying learning rate (cosine), so the late steps stop jittering. Both carry straight into the real network, where every epoch draws new noise for every signal.

## 4. Real noise

`03_download_strain.py` asks GWOSC's API for the O3a 4-kHz HDF5 files of H1, L1 and V1 within six hours of the event and saves them, untouched, in `data/raw/` with their SHA-256 in `MANIFEST.json`: 31 files, 3.49 GB (H1 has no data for two of the 4096-s blocks).

`sim.Strain` holds one detector's strain and a good-or-bad flag for every second: a second is good when the file has data, the CBC category-1 veto passes, and no transient hardware injection (CBC, burst or detchar) is flagged. LIGO's continuous-wave injections run the whole time (their "no injection" flag is never set in H1 and L1); they are weak, steady signals that CBC analyses ignore, and so does this code. A first version required that flag too and found no usable H1 or L1 data at all. `Strain.ifo(start)` builds a bilby interferometer exactly as `scalar_env.data.fetch_off_source_noise` does: the 8-s segment, a 0.2-s Tukey taper, 20–1024 Hz, and a median-Welch PSD (4-s FFTs, 2-s overlap) from the 512 s before the segment. The check that this matches: rebuilt this way, GW190728's own whitened data agree with scalar_env's cached copy to 1e-7 and its PSDs to six digits.

Whitening (`sim.whiten`) divides by bilby's ASD, which includes the taper's power correction (0.9687), and multiplies by sqrt(4/T). Then white noise has unit variance in the real and imaginary part of every bin, and the log likelihood ratio of a signal is Re(d·h*) − |h|²/2, the inner products of your bilby analysis. The check: the median of |w|² is 1.387–1.389 in all three detectors, against 2 ln 2 = 1.386 for unit Gaussian noise. The mean is far higher because of narrow spectral lines (violin modes near 455–507 Hz and 1 kHz) and L1's known excess at 20–30 Hz. Those are real noise, and your bilby likelihood sees them too. In the compressed data they barely show (next paragraphs), because the basis holds only signal-shaped vectors.

`05_prepare_noise.py` processes every usable 8-s segment on the event's grid (starts EVENT_START + 8k), each whitened with its own PSD and compressed (Section 6); the event's own segment is left out. It also marks a split into a training half (the even 512-s blocks away from the event) and a test half, made for training on real noise. The networks no longer train on real noise (Section 7), so every segment is test noise, and only the real-noise exercise of Section 12 uses the split.

Loud-segment veto. About 0.5% of H1 and L1 segments hold lock losses or huge glitches that the one-second flags miss: their compressed power reaches 1e8, against about 800 for white noise (400 complex coefficients, 2 per coefficient). They would swamp the backgrounds. `05_prepare_noise.py` drops every segment above twice its detector's median power: 47 of 3528 in H1, 75 of 5566 in L1, 5 of 4125 in V1. What remains is white to within a few per cent (median coefficient variance 2.00–2.11; white noise gives 2). Ordinary glitches stay: they are part of the real backgrounds. The event and every injection are checked against the same limits, so the backgrounds stay comparable.

## 5. Priors, the box, and the corrections

`sim.prior(model)` takes your own priors from `scalar_env.priors` (vacuum; agnostic cloud with ρ_max = 2e8; superradiance with τ_d = 1e6 yr) and narrows three ranges to a box around GW190728: detector-frame chirp mass 9.0–11.8 (the event's posterior spans 9.95–10.84, your injections 9.0–11.6), distance 100–2000 Mpc (the posterior ends at 1560), and time. Training only where GW190728-like signals live makes the network's job far easier.

The time box is on the arrival time at H1, which the data measure to about a millisecond. In every one of your IMRPhenomXPHM runs of GW190728 with two or three detectors, vacuum or cloud, it is about 32.5 ms after the catalogue time 1248331528.5 (0.1–99.9%: 30.2–34.5 ms over 55 runs), so the box is 32.5 ± 2.5 ms (`sim.T_H1`, `sim.BOX_H1_TIME`). The geocentre time is not boxed: with two detectors it slides with the sky position along the ring that the H1–L1 delay allows, which is why your posteriors have modes at +12 and +48 ms. `sim.draw` draws the H1 time and sets geocent_time = H1 time − H1's delay for the sky position drawn. Within the box this is exactly your prior (geocentre time uniform over ±0.1 s, isotropic sky), because for every sky position the H1 time is then uniform too.

The sky is boxed the same way. With two detectors the data fix the sky mainly through the arrival delay between L1 and H1, which the isotropic prior spreads uniformly over ±10 ms; in the same 55 runs it lies between −5.5 and −3.3 ms. `sim.draw` keeps only sky positions with a delay between −6.0 and −2.5 ms (`sim.BOX_L1_DELAY`), 17.5% of the sky, by drawing from your prior and rejecting the rest, which leaves the prior restricted to the box. The point of both boxes is the network's workload: it never has to learn signals at times or sky positions that GW190728-like data cannot come from. The first network in the ±5 ms time box, without a sky box, reached a validation loss of 0.5905 against 0.608 for the same network in a box ten times wider in time; in the final box (±2.5 ms and the sky window) the same network reached 0.552. The event and the null signals of Section 9 (drawn from your posterior) lie inside both boxes. Your injections do not, which is the next paragraph.

A second mistake, caught before it cost a result: all 60 of your injections that Section 8 compares with sit at one sky position (ra 5.0, dec 0.3), where the L1–H1 delay is +0.4 to +0.8 ms, far outside GW190728's window. The first network in the final box was compared with data it had never seen, and its injection numbers meant nothing (`logs/08_trial_box2_main.log`). `check_injection_box.py` reads the posteriors of your 145 two-detector injection runs (`outdir/inj*_det_*`): the 105 with a narrow posterior put the delay between −1.05 and +2.76 ms; the other 40 belong to quiet vacuum injections whose posteriors fill the sky and ±100 ms in time. So the accuracy check of Section 8 uses twin networks, trained exactly like the others but with the sky window moved to −1.2 to +2.9 ms around the injections. `GWNET_BOX=injections` in the environment of `06`, `07`, `08` and `train_all.sh` selects that window (`sim.SKY_BOXES`); the twins' data, networks and results carry the suffix `_injections` (`data/simulations_injections/`, `models/injections/`, `results/validation_injections.json`). The networks of GW190728's box are compared with the event, the twins with the injections.

A box need not hold the whole posterior, as long as you account for what leaks out. With P(box | d) the posterior probability of the box under each model, ln B(full) = ln B(box) + ln[P_cloud(box)/P_vacuum(box)] − ln[P_cloud(box | d)/P_vacuum(box | d)]. The last term is zero when both posteriors lie inside the box, and it nearly cancels when they leak alike (time and sky are measured the same way in both models). `check_injection_box.py` computes P(box | d) for every injection run (`results/injection_box_probability.json`). For most injections it is above 0.95 under both models; for the nine quietest it is below 0.1, and those test nothing about a boxed network. `08_validate.py` therefore compares the twins with the exact ln B restricted to the box, exact + ln[P_cloud(box | d)/P_vacuum(box | d)], and counts only injections whose two posteriors lie at least half inside it (48 of 59).

A mistake worth learning from: the first version boxed the geocentre time at 1248331528.5 ± 10 ms, taking the catalogue time for the merger time. It is rounded, and GW190728 reaches H1 32.5 ms later, outside every training signal (their H1 times reached +31 ms at most). The networks trained in that box saw your injections at their own times, but at the event they were meaningless (ln B −4.7 against your −0.6). What caught it: comparing the box with your posteriors (`geocent_time`, and the H1 arrival time, in `outdir/gw190728_*`). Every box needs that check against every data set the network will see (Section 10). The 1.5 million signals already simulated were moved into a ±5 ms box by `06b_shift_training_set.py` (`data/simulations_5ms`), because a change of coalescence time is only a phase ramp exp(−2πifτ) in every detector; for the final box, which also restricts the sky, they were simulated afresh.

The box changes ln B by a constant you can compute. If a likelihood lies inside the box, each model's evidence over the box is its full-prior evidence divided by that model's prior probability of the box. The two probabilities differ, because the vacuum prior cuts m2 < 5 and the cloud priors carry constraints that depend on the masses. So ln B(full) = ln B(box) + ln P_cloud(box) − ln P_vacuum(box), and `sim.box_correction` gets the two probabilities by sampling your priors (only the chirp-mass cut matters: distance, time and sky have the same prior in both models and no constraint involves them). Your reported ln B also carries the +0.18 mass-cut offset (`scalar_env.inference.mass_cut_offset`), so the network's ln B on your scale is

ln B = logit + box correction + mass-cut offset,

with both numbers in `results/corrections.json`: the mass-cut offset is +0.180 (your 0.18, recomputed), the box correction −0.078 for the agnostic prior and −0.089 for the superradiance prior, so ln B = logit + 0.103 (agnostic) or logit + 0.092 (superradiance).

## 6. Signals and compression

`sim.Signals` makes detector signals at the event's time and sky geometry (antenna patterns at the event's GPS time), with your waveform generators (`scalar_env.injections.waveform_generator`: IMRPhenomXPHM, and the cloud model harmonic by harmonic), whitened with the event's own PSDs. Noise segments are whitened with their own PSDs, so signal and noise match exactly at the event and up to the PSD drift elsewhere. A cloud waveform costs 26 ms, a vacuum one 23 ms (`00_time_waveform.py`).

Each detector's whitened 20–1024 Hz data are 8033 complex numbers. `04_build_basis.py` finds an orthonormal basis V of a few hundred vectors that holds nearly all of every signal (an SVD of 12,000 simulated signals of all three models), and data are compressed to V^H w. Because V is orthonormal, compressed white noise is still unit-variance white noise, and inner products between signals are kept up to the energy the basis misses.

A bug worth learning from: the first version took the basis from the columns of W^H (W: signals in rows), which span the complex conjugates of the signals. The conjugate of a chirp is nearly orthogonal to every chirp, so that basis lost almost 100% of every test signal. The test that caught it, the energy lost on held-out signals, is printed by `04_build_basis.py` on every run; never use a compression without that number.

With the fix (`logs/04_basis.log`, the basis for the H1-arrival box of Section 5), 400 vectors per detector keep almost everything: the median signal loses 1e-7 of its energy and 99% lose less than 2.3e-5, which at the event's SNR² of 161 is at most 0.004 in SNR². With 300 vectors the 99th percentile loses 0.04–0.16, with 200 it loses 0.4–1.2, too much for ln B. So the networks see 400 complex numbers per detector: 1600 inputs for H1+L1, 2400 with Virgo.

`06_make_training_set.py` simulates the training signals of the three models (no noise): 300,000 each in the box of Section 5, at 100–170 signals per second on 10 cores (clouds are slower), stored in float16 in `data/simulations/` (1.4 GB per model), in blocks of 50,000 that a rerun skips when finished. With the argument `loud` it makes a second set, `data/simulations_loud/`, 100,000 per model from the same priors cut to distances below 1100 Mpc (`sim.LOUD_DISTANCE`). Why: in the prior only 4–7% of signals are louder than SNR 10, yet GW190728 (SNR 12.7), your injections and every null signal of Section 9 are that loud; 94–98% of those loud signals lie below 1100 Mpc, so the loud set more than doubles them. Section 7 explains how training weights the loud set so that the network still learns your prior's ln B. With `GWNET_BOX=injections` in the environment, the same commands make the twins' sets of Section 5 (`data/simulations_injections/`, `data/simulations_loud_injections/`, other seeds).

## 7. The network and its training

`net.EvidenceNet` starts with a template layer (`net.Templates`): 512 learned complex templates h_k, each spanning all the detectors' compressed data and cut into six frequency bands. For each template the layer passes on the inner product with the whole template, ⟨h_k, d⟩ = Σ conj(h_k) d, as its real part, its imaginary part and its modulus; then the modulus of each band's inner product c_b; and the phase of each band relative to the next, as c_b conj(c_b+1) / sqrt(|c_b| |c_b+1| + 1). That is a matched-filter bank whose templates are learned: the whole-template modulus is the phase-maximised filter output, which does not change when the signal's phase does, so a few hundred templates can serve signals of every phase. The band moduli and relative phases do not change with the signal's phase either, and they are what a cloud's dephasing changes (the end of this section). Then a linear layer to 512 units, then to 256, four residual blocks (each adds a learned correction, x + f(x), with LayerNorm keeping the scale steady), and a final linear layer to one logit. SiLU units because ln B is a smooth function of the data. For H1+L1 that is 10.6 million parameters (13.0 million with Virgo), most of them in the templates and the first linear layer. Version 1 of the networks had whole templates only (2.27 million parameters); it is kept in `models/v1/`, with its logs and results in `logs/v1/` and `results/v1/`.

Why templates. The first version had no template layer, only a plain linear map of the 1600 numbers. Trained the same way (`logs/07_trial_plain_mlp_agnostic_HL_s0.log`), it reached a validation loss of 0.630 and passed the coverage test of Section 8 (χ²/bin 0.87 in Gaussian noise, 1.45 in real noise), yet on your injections it failed: RMS difference 2.9 from the exact ln B, correlation 0.17, and the cloud injections whose exact ln B is +3 to +7 came out vacuum-like, near −2.5 (`logs/08_trial_plain_mlp.log`). A coverage test averages over the prior, where most signals are quiet and ln B is near zero, so it cannot see a failure on the rare loud signals that matter here; only the comparison with exact ln B values can. A plain linear layer has to learn a separate direction for every phase of every signal; the template layer gets the phase for free, and the validation loss fell from 0.630 to 0.608 (`logs/07_trial_templates_old_box_agnostic_HL_s0.log`, made in the old box of Section 5).

`07_train.py <prior> <network> <seed>` trains one network. Every time a signal is used it gets fresh Gaussian noise: unit variance in every real and imaginary part, which is what whitened noise has and what bilby's likelihood assumes. Binary cross-entropy, Adam, cosine-decaying learning rate. The last 5% of the signals are the validation set, checked every five epochs in Gaussian noise and in real noise (every segment of `05`, drawn the same way at every check); its loss falling with the training loss means the network learns the problem, not the training set. `train_all.sh` trains three seeds of each of the four networks (agnostic and superradiance priors, H1+L1 and H1+L1+V1) for 60 epochs, each logged in `logs/07_<prior>_<network>_s<seed>.log`. Seeds matter: three networks trained alike but from different random starts give three answers, and their spread is the network's own error bar.

Why Gaussian noise, when the plan said real noise. The first network trained on real noise: every time a signal was used, it got a random segment in each detector from the training half of `05` (1573 segments in H1, 2576 in L1, 3.5 and 5.7 hours). Its log, `logs/07_real_noise_trial_agnostic_HL_s0.log`:

| Epoch | Training loss | Validation loss (unseen real noise) |
|---|---|---|
| 5 | 0.607 | 0.987 |
| 10 | 0.437 | 1.106 |
| 15 | 0.377 | 1.062 |
| 20 | 0.341 | 1.146 |

A validation loss above ln 2 = 0.693 is worse than answering 50/50 every time: the network was confidently wrong on noise it had not seen. It had memorised the noise. By epoch 5 each H1 segment had been used about 3,000 times. The likely mechanism: a network that recognises the segment in the data can subtract it and see the signal without noise, which is far easier to classify (hence a training loss far below the 0.63 that the honest network below reaches); on new noise the subtraction is wrong, and so is the answer. Time slides did not help: they multiply the combinations of segments, not the segments, and the network can learn each detector's segments separately.

The cure is the toy's lesson (Section 3) taken literally: noise the network never sees twice. Gaussian noise is free and endless. Trained on it (`logs/07_trial_plain_mlp_agnostic_HL_s0.log`, the plain network of the old box), the three losses fall together, from 0.679 at epoch 5 to 0.629 for training, 0.630 for validation in Gaussian noise and 0.631 in real noise at epoch 60. That the real-noise loss sits only 0.001 above the Gaussian one is the first sign that, after the veto, real noise looks Gaussian to the network. What the network learns is then your own number, the ln B of bilby's Gaussian likelihood, which Section 8 compares it with. Real noise enters where it belongs: in the checks, the backgrounds and the time slides (Section 9), where the event and its background go through the same network (your rule 1), just as an LVK search computes its statistic under a Gaussian assumption and measures its background in real noise. A network that learns real noise itself would need weeks of noise, or augmentations that make every segment look new (continuous time shifts); that is a possible extension, not this project.

Putting the effort where the event is. In the prior only 4–7% of signals are louder than SNR 10 (Section 6), so a network trained on the prior spends nearly all its effort on quiet signals, whose ln B is near zero, and learns the loud ones, the event's regime, from a few per cent of its data. Two things put more weight there without changing what the network learns.

The loud set. When `data/simulations_loud/` holds both models, `07_train.py` adds it to the training set. Its signals come from the prior cut to distances below 1100 Mpc, so the training set is a mixture: a fraction 1 − λ drawn from the prior and λ from the cut prior (λ = 200,000/770,000 = 0.26). Each signal is weighted by prior/mixture = 1/[(1 − λ) + λ·1(D < 1100)/p], with p = 0.26 the prior probability of D < 1100 Mpc (`sim.loud_fraction`): 0.57 below the cut, 1.35 above. The weighted loss is the loss under the prior, so its minimum is still your prior's ln B; the network just sees 2.4 times as many loud signals. The weight depends on the distance alone, whose prior is the same in every model, so the classes stay balanced (the log prints the weights' range and mean, which must be 1).

Power weighting. Each sample's loss is also multiplied by u = 1 + (excess power)/40, clipped to 1–8, where the excess power is the data's total power minus the noise's (on average the signal's SNR²). A factor that depends only on the data does not move the minimum: at every d the best output is still P(cloud | d). It only tells a network of limited size where to be most accurate. In the ±5 ms trial it changed little (validation loss 0.5932 against 0.5905 without it, the event −5.1 against −4.3, the cloud injections RMS 5.1 against 5.5). It was kept because it cannot bias the answer and points the effort at the event's loudness, but it was not tested on its own in the final box.

The trials, all agnostic H1+L1, seed 0, 60 epochs (logs `07_trial_*` and `08_trial_*`, networks in `models/trials/`, validations in `results/trials/`):

| Trial | Box | Training signals (both classes) | Validation loss, Gaussian noise | GW190728 ln B (exact −0.60) |
|---|---|---|---|---|
| plain_mlp | old (catalogue time ± 10 ms) | 950,000, no template layer | 0.6301 | outside the box |
| templates_old_box | old | 950,000 | 0.6082 | outside the box |
| newbox_plain | H1 arrival ± 5 ms, whole sky | 950,000 (shifted) | 0.5905 | −4.31 |
| power | H1 arrival ± 5 ms, whole sky | 950,000, power weighting | 0.5932 | −5.06 |
| box2_main (A) | final: H1 ± 2.5 ms, sky window | 570,000, power weighting | 0.5520 | −4.57 |
| box2_loud (B) | final | 570,000 + 200,000 loud, power weighting | 0.5453 | −2.89 |

Losses compare only within one box, because a narrower box is also an easier problem. Within the final box the loud set lowered the loss from 0.5520 to 0.5453 and moved GW190728 from −4.57 to −2.89, two thirds of the way to the exact value; `check_subtle_clouds.py` (Section 8) shows it also separates clouds like your injected ones better (AUC 0.832 → 0.855). So every network since uses the loud set, and trial B became version 1's seed-0 network (its log copied to `logs/v1/07_agnostic_HL_s0.log`).

Why bands (version 2, 2026-12-06). Version 1 was calibrated but coarse: on your injections its ln B rose with the exact one at a quarter of the rate (Section 8). Either it had too few training signals as loud as the event, or it could not compute what ln B depends on. `check_loud_fit.py` tells the two apart. It gives training signals and held-out signals of the same loudness fresh noise and compares the network's loss on each. A network short of data fits its training signals better than new ones. Version 1's agnostic H1+L1 networks did not, in either box: the two losses agree within their errors in every SNR bin up to 25 (`logs/v1/check_loud_fit.log`; clouds at SNR 13–16: 0.18 on training signals, 0.15 ± 0.04 held out). More signals of the same kind could not help; the network itself had to change.

What it lacked: a cloud's dephasing grows towards low frequency (as f^(−37/6) in your cloud model) and lives below about 50 Hz, while a template's overlap with the data adds up the whole band, where a small phase drift at low frequency is averaged away by the rest of the signal. The chi-squared test of matched-filter searches cuts each template into frequency bands for the same reason. So version 2 cuts every template into six bands of equal signal power (edges near 20, 51, 70, 91, 124, 200 and 1024 Hz; each network finds them from its own starting templates, `logs/07_*.log`) and passes on each band's modulus and the phase of each band relative to the next. Two more changes came with it. The templates start as 512 simulated signals (half vacuum, half cloud, from the loud set, each normalised so that its overlap with data is an SNR) instead of random vectors, so the layer is a matched-filter bank from the first step (`net.signal_templates`). And training runs its products in half precision (`torch.autocast`), 1.7 times faster; the rounding, about 1e-3 of each input, is far below the unit noise in every input. The same network trained in full precision reached validation loss 0.5327 against 0.5322 in half precision (`logs/07_trial_bands_fp32_unsaved_injections_agnostic_HL_s0.log`; that network was lost to a missing folder before it was saved).

The trials against your exact ln B, all twins (agnostic H1+L1, seed 0, 60 epochs, the 48 usable injections of Section 8; `logs/08_trial_*_injections.log`, `results/trials/*/validation_injections.json`):

| Twin network, seed 0 | Validation loss | Slope against exact | Correlation | Vacuum: median diff., RMS, correlation | Clouds: median diff., RMS |
|---|---|---|---|---|---|
| version 1, whole templates (`baseline`) | 0.5379 | 0.23 ± 0.06 | 0.51 | +0.25, 1.69, 0.23 | −3.78, 4.94 |
| six bands (`bands`) | 0.5322 | 0.45 ± 0.06 | 0.75 | −0.08, 1.45, 0.41 | −3.22, 3.92 |
| eight bands, the lowest cut in three (`bands8`) | 0.5320 | 0.44 ± 0.06 | 0.72 | −0.09, 1.52, 0.37 | −3.33, 3.95 |

Six bands doubled the slope and raised the correlation from 0.51 to 0.75. Cutting the lowest band (20–51.6 Hz) into three changed nothing beyond the noise and cost a quarter more time, so version 2 has six. The two six-band seed-0 networks (twin and event box) were trained exactly as the final ones are, so they are the final seed-0 networks. In GW190728's box the six-band network reached validation loss 0.5410 (version 1: 0.5453). A quick null of 12,000 noise draws for each seed-0 network (`09_science.py 0.1`, `results/trials/{baseline,bands}/science.json`) shows the gain where it matters: clouds like your campaign's at the event's parameters beat the null's 99% point 38% of the time, against 14% for version 1. It gives GW190728 itself less, not more: −4.86 against −2.89 (exact −0.60), at the null's 21st percentile; Section 8 takes this up. The cost: 20 minutes per H1+L1 network instead of 13, and files of 42 MB instead of 9.

A failure worth learning from: the first six superradiance networks trained to NaN, a loss of nan at every check from epoch 5 on, while the six agnostic networks trained normally. One signal did it. Row 98581 of the superradiance loud set was NaN in every coefficient. Its parameters (mass ratio 0.17, a nearly aligned primary spin of 0.70) make IMRPhenomXPHM itself fail: the vacuum waveform reaches |h| ≈ 1e17 at 786 Hz, the whitened signal 1e40, and the compression overflows complex64 to infinity and then NaN. One NaN in a batch makes the loss NaN, the gradient puts NaN into every weight, and the network never recovers. `07_train.py` now zeroes any non-finite signal, gives it zero weight, and prints how many it found: one, in the superradiance loud set, out of 1.2 million signals in the event's box. Bilby gives such a waveform zero likelihood for any real data, so dropping it changes ln B by the prior mass of such points, a few times 1e-6 (one in 400,000 superradiance draws). `09_science.py` drops such signals from its own simulations the same way. The lesson: one bad simulation is enough, so scan every training set for non-finite values before training on it.

## 8. Validation: can the networks be trusted?

`08_validate.py` makes three checks, and you should read its output (`results/validation.json`, figures in `results/validation/`) before any result of Section 9.

Calibration (blind coverage test): on the held-out simulations, group the samples by the probability the network gives them, P(cloud) = 1/(1 + e^−lnB), in ten bins; in each bin the fraction that really are clouds must equal the mean P. The χ² per bin should be about 1. This is the evidence-network version of your P–P plots, and it needs no exact answer. It runs twice: in Gaussian noise, which tests the training, and in real noise, which tests whether real noise (after the veto) is Gaussian enough for the networks' answers to hold there.

Precision: the standard deviation of ln B across the three seeds, on the same data.

Accuracy: the networks of GW190728's box are compared with GW190728 itself (`reweighted_lnb.json`; for agnostic H1+L1 the mean of your four runs). The twin networks of the injections' box (Section 5) are run on your own injection campaigns, rebuilt exactly (same noise segment, same PSD, same signal, same time, by `sim.injection_data`), and compared with the exact ln B of `injection_virgo_det.json` and `injection_virgo_det_cloud.json` (script 30: exact likelihood, mass-cut offset included), restricted to the box with each run's P(box | d) as Section 5 explains (run `check_injection_box.py` first). Only injections whose two posteriors lie at least half inside the box count, and for H1+L1+V1 only those whose reweighting has an effective sample size of at least 30, as in your paper. inj028 (the unvetoed glitch) and anything above the loud-segment limit are left out of the statistics. Run it twice: `08_validate.py` for the event's networks (`results/validation.json`), and with `GWNET_BOX=injections` for the twins (`results/validation_injections.json`).

Sensitivity to clouds like yours, with no exact answer needed: `check_subtle_clouds.py` takes simulated signals as loud as GW190728 (noise-free SNR 10–16), gives each a fresh Gaussian-noise draw, and compares the network's ln B for vacuum signals, for clouds near your injected parameters (α 0.09–0.15, ρ 1–3e7 g/cm³, about 1% of the agnostic prior) and for all clouds. The area under the curve (AUC) is the chance that a cloud scores above a vacuum signal: 0.5 means blind, 1 means perfect.

Is the event fed in correctly? `check_event_data.py` (`logs/check_event_data.log`) takes the maximum-likelihood sample of your GW190728 vacuum posterior, makes its signal the way the training signals are made, and the event's data the way 08 and 09 make them. The compressed data reproduce bilby's numbers for that sample: optimal SNR 7.31 in H1 and 11.43 in L1, the same before and after compression, and matched-filter SNR 7.90 and 10.77 against bilby's 7.90 and 10.78. With that signal subtracted, the noise left is white to within its own scatter (power 1.02, 1.04 and 0.93 of white noise in H1, L1 and V1; 800 numbers per detector scatter by ±0.05). And 99.9–100% of each GW190728 posterior the comparison uses lies inside the box, so the box term of Section 5 is zero for the event. Any difference between the networks and your exact ln B at the event is therefore the networks' own error, not a fault in the data path.

Results in GW190728's box (`logs/08_validate.log`, `results/validation.json`, figures in `results/validation/`). Each row is three networks; their ln B is the mean ± the standard deviation of the three. The exact values are yours (`reweighted_lnb.json`; for agnostic H1+L1 the mean of `gw190728_env`, its two seeds and `gw190728_env_rho_max2e8`, all with ρ_max = 2e8). There is no superradiance H1+L1+V1 run with these PSDs to compare with.

| Networks | Validation loss, Gaussian noise | Coverage χ²/bin, Gaussian / real noise | Seed spread of ln B, median / 90% | GW190728, networks (version 1) | GW190728, exact |
|---|---|---|---|---|---|
| agnostic H1+L1 | 0.5394–0.5410 | 0.81 / 2.21 | 0.12 / 0.36 | −4.20 ± 0.54 (−3.38 ± 0.34) | −0.60 ± 0.23 |
| agnostic H1+L1+V1 | 0.5447–0.5449 | 1.57 / 2.03 | 0.13 / 0.38 | −3.66 ± 0.43 (−3.39 ± 0.59) | +0.49 ± 0.25 |
| superradiance H1+L1 | 0.5914–0.5934 | 0.83 / 2.28 | 0.11 / 0.32 | −0.75 ± 0.41 (−0.25 ± 0.15) | +0.64 ± 0.23 |
| superradiance H1+L1+V1 | 0.5947–0.5953 | 0.49 / 1.43 | 0.11 / 0.33 | −0.52 ± 0.45 (+1.15 ± 0.68) | none |

The superradiance losses are higher because its clouds overlap more with vacuum signals; losses compare only within one prior, and each is below version 1's (0.5453–0.5466, 0.5488–0.5513, 0.5992–0.6004 and 0.6011–0.6021). Calibration holds: every coverage curve lies on the diagonal to within about 0.03 in probability, in Gaussian and in real noise (`coverage_*.png`). With 30,000 samples the error bars are so small that deviations of 0.02 already give χ²/bin 2, which is what the networks show in real noise. Precision: three networks trained alike agree to 0.11–0.13 in ln B on half of the validation data and to 0.32–0.38 on 90% of it, as in version 1.

Accuracy on your injections, from the twins (`logs/08_validate_injections.log`, `results/validation_injections.json`, plots `results/validation_injections/exact_*.png`; version 1's in `results/v1/`). The twins trained as well as the event's networks: validation loss 0.532–0.533 (H1+L1) and 0.538–0.539 (H1+L1+V1), coverage χ²/bin 0.8–2.4, seed spread 0.13–0.14 (median), and none of their 800,000 signals failed. Of your 59 injections (inj028 vetoed), 48 count for H1+L1 and 45 for H1+L1+V1 (both posteriors at least half inside the box, ESS ≥ 30). Version 1's values in brackets:

| Twins against your exact ln B (in the box) | Vacuum, H1+L1 | Vacuum, H1+L1+V1 | Cloud, H1+L1 | Cloud, H1+L1+V1 |
|---|---|---|---|---|
| injections used | 38 | 36 | 10 | 9 |
| mean exact ln B | −3.26 | −3.20 | +2.60 | +2.63 |
| mean network ln B | −3.42 (−3.16) | −3.21 (−2.95) | −0.60 (−1.68) | −1.15 (−1.80) |
| median of network − exact | −0.10 (+0.06) | −0.06 (+0.27) | −3.35 (−3.66) | −3.43 (−4.33) |
| RMS of network − exact | 1.45 (1.62) | 1.64 (1.66) | 3.90 (4.86) | 4.21 (4.82) |
| correlation with exact | 0.41 (0.23) | 0.16 (0.15) | 0.61 (0.54) | 0.70 (0.69) |

Over all usable injections the networks' ln B now rises with the exact one at 0.44 ± 0.06 of its rate with two detectors (version 1: 0.25 ± 0.05; correlation 0.75 against 0.56) and at 0.33 ± 0.06 with Virgo (0.23 ± 0.06; correlation 0.65 against 0.51). Most of the gain is on clouds: the two-detector networks put your cloud injections at −3.4 to +5.1 (version 1: −4.5 to +1.4), while the vacuum ones stay centred on the exact mean. On the simulated clouds of `check_subtle_clouds.py` the seed-0 network's AUC rose from 0.855 to 0.882 (`logs/check_subtle_clouds.log`). So version 2 is calibrated, reproducible, unbiased on average for vacuum signals and nearly twice as sharp as version 1, but still coarse: clouds come out 3.4 too low at the median, and from one vacuum injection to the next the networks follow the exact ln B only weakly (correlation 0.41 with two detectors, 0.16 with Virgo). `check_loud_fit.py` on the new seed-0 network finds training and held-out losses still in agreement (`logs/check_loud_fit.log`), so the network, not the data, still sets the limit.

At GW190728 version 2 moved away from your exact values, not towards them. The event's networks lie below them by 1.4 (superradiance H1+L1) and by 3.6 and 4.1 (agnostic H1+L1 and H1+L1+V1), far outside their seed spread, and give the event about what they give a typical vacuum signal from its own posterior: the agnostic null of Section 9 has median −3.99, the event −4.20 (H1+L1). In your exact analysis GW190728 sits 2.9 above the mean of your 15 matched vacuum injections (−3.47 ± 1.77, `PAPER_MAP.md`, 2026-10-16), as one of them, inj032, also does; the twins put inj032 at −3.30 against its exact −0.32 (version 1: −2.97). The next vacuum injections in exact ln B miss the same way (inj013: exact −0.63, networks −3.79; inj042: −0.85 and −5.47). So whatever raises the exact ln B of these vacuum data sets, and of GW190728, the networks do not count as a cloud, while they now see real clouds better. Two readings fit, and neither is tested here: the networks may lack the resolution for such small fluctuations; or the cause is noise below 50 Hz that the Welch PSD underestimates, where your reanalysis found ln B most sensitive to the PSD, which bilby's likelihood takes at face value and the cloud's low-frequency freedom can partly absorb, but which the networks, trained on noise of exactly unit variance, never saw. For the superradiance prior they keep more: the event is 1.6 above their null median (H1+L1), against 2.3 above the mean of your 15 in the exact analysis. Version 1's superradiance H1+L1+V1 networks gave the event 1.4 more than its H1+L1 ones, mostly because they added 1.1 to any Virgo data (Section 9); version 2's give it 0.2 more.

## 9. GW190728

`09_science.py` uses the networks for what nested sampling could not afford.

Matched null: 40,000 vacuum signals drawn from your own GW190728 vacuum posterior (`outdir/gw190728_vacuum`), each placed in three different combinations of real noise: 120,000 realisations of "the event's posterior with the noise replaced", the null your review found right for a statistic that depends on the posterior. The event's false-alarm probability is the fraction of them at or above its ln B.

Virgo time slides: GW190728's own H1 and L1 data with Virgo's replaced by every Virgo segment (4,120), against the event's own rise ln B(H1+L1+V1) − ln B(H1+L1).

Power: 10,000 cloud signals (α = 0.12, ρ = 1.9e7 g/cm³, the values of your cloud campaign) at the event's posterior, in real noise; the fraction that rise above the null's 90% and 99% points says how often a cloud like that would be seen.

Results of version 2 (`logs/09_science.log`, `results/science.json`, figures in `results/science/`; 8 minutes on your laptop). Version 1's are in `results/v1/science.json`.

| Networks | GW190728 | Null median (sd) | FAP | Clouds above the null's 90% / 99% point | Version 1: FAP; clouds above the 99% point |
|---|---|---|---|---|---|
| agnostic H1+L1 | −4.20 | −3.99 (1.01) | 0.605 | 0.85 / 0.40 | 0.475; 0.20 |
| agnostic H1+L1+V1 | −3.66 | −3.98 (1.02) | 0.370 | 0.79 / 0.30 | 0.571; 0.16 |
| superradiance H1+L1 | −0.75 | −2.34 (0.97) | 0.080 | 0.93 / 0.63 | 0.041; 0.55 |
| superradiance H1+L1+V1 | −0.52 | −2.36 (0.95) | 0.054 | 0.94 / 0.62 | 0.011; 0.52 |

The FAPs' statistical errors are 0.0007–0.002, slightly too small because each signal appears in three noise draws. None of the 50,000 simulated signals failed (the check of Section 7). Virgo slides: the agnostic rise is +0.54 against a slide median of +0.40 (p = 0.14 ± 0.01), the superradiance rise +0.24 against +0.14 (p = 0.34 ± 0.01).

How to read them. By your rule 1 these p-values are valid for the networks' statistic, however far it is from the exact ln B. No network finds GW190728 unusual. The agnostic networks put it in the body of its null (FAP 0.60 and 0.37); your exact analysis put it at 1 of 15 (0.07). The superradiance networks put it at FAP 0.08 with two detectors and 0.05 with three, before a trials factor of up to four for the four statistics; your exact analysis put it at 3 of 15 (0.20 ± 0.10) with two. With only 15 injections the exact numbers are uncertain, and the two nulls are not the same test (the event's own parameters here, matched injections elsewhere on the sky there).

Two things changed from version 1. First, the networks are sharper statistics: a cloud like your campaign's at the event's parameters beats the null's 99% point 30–40% of the time for the agnostic networks (16–20% in version 1) and 62–63% for the superradiance ones (52–55%). Second, Virgo no longer moves the answer by itself. Version 1's superradiance H1+L1+V1 networks gave GW190728 FAP 0.011, but mostly because they added about 1.1 to the event's H1 and L1 data with any Virgo segment at all (their slide median was +1.13). Version 2's add 0.14, and with Virgo the event's FAP, 0.054, is close to its two-detector value. Neither Virgo rise stands out against the slides.

## 10. Limits: what to check before relying on any of this

- The box: ln B(full) = ln B(box) + correction holds only if every likelihood lies inside the box (or leaks out alike under both models, Section 5). GW190728's posteriors do. Your injections lie in another part of the sky, so the accuracy check uses twin networks trained the same way there: it measures the method, not the event's own networks. Any new data set needs the same comparison of its posterior with the box before a network's ln B means anything.
- Twin and event networks differ only in the sky window (−1.2 to +2.9 ms against −6.0 to −2.5 ms, a fifth and a sixth of the sky), so they should be about equally accurate, but the antenna patterns and the SNRs they see differ.
- Whitening: training signals are whitened with the event's PSDs, noise with its own. At the event and its injections (within 20 minutes) the two agree; hours away the PSD drifts by up to tens of per cent, which the network sees as slightly mis-scaled signals.
- Gaussian training: the networks learn the Gaussian-likelihood ln B, as bilby computes it. A glitch moves their ln B as it moves bilby's (inj028), and only the real-noise backgrounds account for that.
- Waveform: all signals are IMRPhenomXPHM with your cloud model, as in your analysis; the networks know nothing about SEOBNRv4PHM or waveform error. Where IMRPhenomXPHM fails (one signal in 1.2 million, Section 7) the signal is dropped, as bilby's zero likelihood there effectively does.
- Noise: twelve hours of O3a around the event, after the loud-segment veto. The backgrounds are as good as that noise is typical of the event's.
- Exactness: the networks approximate the Bayes factor. Their p-values are valid anyway, because the event and the background go through the same network (your own rule 1); their ln B equals bilby's only as far as Section 8 shows.
- Resolution: still the main limit. Version 2 follows your exact ln B at 0.44 of its rate on the injections (0.33 with Virgo; version 1: 0.25), and at GW190728 it lies 1.4–4.1 below it (Section 8). Its ln B is a valid test statistic, sharper than version 1's, not a stand-in for the exact ln B of one data set. Ways to sharpen it further, none tried yet: inputs measured relative to a fiducial waveform, as relative binning does; a network trained only where the event's posterior lies, corrected by the posterior's probability of that region as in Section 5; more templates or a wider network; training noise whose low-frequency level varies as the real noise's does, which would also test the PSD reading of Section 8; and the exponential (l-POP) loss of Jeffrey & Wandelt for the tails.

## 11. Running it again

From the Ubuntu terminal, in order (times on your laptop):

```bash
cd /mnt/q/gw_evidence_net/scripts
PY=~/gwenv/bin/python
$PY 03_download_strain.py                                 # 3.5 GB from GWOSC; skips finished files
$PY 04_build_basis.py                                     # ~10 min
OMP_NUM_THREADS=1 $PY 05_prepare_noise.py 400             # ~3 min
OMP_NUM_THREADS=1 $PY 06_make_training_set.py 300000 400 main   # ~2 h for the three models; resumable
OMP_NUM_THREADS=1 $PY 06_make_training_set.py 100000 400 loud   # ~40 min
bash train_all.sh 60                                      # 12 networks, ~20 min each, ~4.5 h
$PY check_event_data.py                                   # the event's SNRs against bilby's, P(box | d)
$PY 08_validate.py                                        # calibration and GW190728, ~1 min
OMP_NUM_THREADS=1 $PY 09_science.py                       # backgrounds, Virgo slides, power, ~8 min
# the twins of Section 5, for the check against your injections:
$PY check_injection_box.py                                # P(box | d) of every injection run
export GWNET_BOX=injections
OMP_NUM_THREADS=1 $PY 06_make_training_set.py 300000 400 main vacuum agnostic
OMP_NUM_THREADS=1 $PY 06_make_training_set.py 100000 400 loud vacuum agnostic
bash train_all.sh 60 agnostic                             # 6 twin networks, ~2.5 h
$PY 08_validate.py                                        # the twins against your injections, ~2 min
unset GWNET_BOX
$PY check_loud_fit.py agnostic HL 0                       # training against held-out loss, by SNR
python3 ../tools/make_github.py                           # rebuild Github/, the public copy
```

Long jobs can be paused with Ctrl+C and rerun: 06 and train_all.sh skip finished work. Everything they write stays in this folder on Q:.

`release/networks_v2.zip` holds the 18 version-2 networks and `data/basis.npz`, for the GitHub release; unzipped in the project root it restores both, so a rerun can skip 04, the loud sets and the training. The basis has to travel with the networks: they see data only through it, and a rebuilt basis need not match it, since each SVD vector is defined only up to a phase.

## 12. Exercises

1. In `02_toy_network.py`, replace the fresh simulations by one fixed set of 200,000 and watch `toy.check` fail. Then restore fresh data but remove the cosine schedule. Which change costs more?
2. Plot the first-layer weights of the toy network (`model[0].weight`). Do they look like the template?
3. In `04_build_basis.py`, put back the bug (use `W.conj().T` instead of `W.T`) and watch the lost fraction. Why does the conjugate of a chirp miss every chirp?
4. Take one injection from `results/validation.json` where the network and the exact ln B disagree most, and look at its noise segment: is it glitchy?
5. Change the loud-segment limit in `05_prepare_noise.py` from 2x to 1.3x the median and rerun 09: does GW190728's false-alarm probability move?
6. Watch a network memorise real noise (Section 7). In `07_train.py`, set `train_pools = net.noise_pools(dets, "train", n_basis, device)`, pass it to `net.add_noise` in the training loop, and validate with the `"test"` half. Then try a smaller network or fewer epochs: can you stop the memorisation without more noise?
