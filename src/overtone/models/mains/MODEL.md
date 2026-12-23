---
name: mains
stage: fit
kind: noise
version: 1.3
---

# Mains model

## Source (physics)
Power-grid mains pickup at 60 Hz and its harmonics (120, 180 Hz). The grid frequency wobbles by about 10 mHz
on scales of tens of seconds, so the lines are not stationary sinusoids. All harmonics are phase-locked to one
grid phase.

## Model
Each harmonic n is `Re[a_n(t) exp(i n phi(t)) exp(2 pi i n 60 t)]` with a complex, slowly varying coupling
`a_n(t)` (cubic splines, 64 s knots) and one shared grid phase `phi(t)`. The grid frequency deviation
`d phi/dt / 2 pi` is a Matern-3/2 process (sigma, ell) plus a slow Ornstein-Uhlenbeck wander.

Harmonics 1-3 drive the tracker. Harmonics 4-20 are template-only: their couplings are least-squared on the
tracked phase n*phi(t), each with its own basis (constant, Legendre-2, or cubic splines with 1920...64 s knots)
chosen by blocked 5-fold cross-validation, jointly with a fixed sinusoid at exactly 60n Hz that is not part of
the template (it keeps comb teeth, e.g. the H1 16 Hz comb at 240/480/720/960 Hz, out of the mains model). A
harmonic is kept only if its tracked-phase coupling is significant (chi2 of Legendre-0/-2 couplings against
the noise measured 2.5-4.5 Hz away, p < extra_alpha / number of harmonics) and its CV gain is positive.
The gate uses only the Legendre-0 and -2 couplings, so it is conservative: a harmonic whose coupling is
mostly fast amplitude modulation can fail it and is then left out of the template.

Carrier envelope (v1.3, `envelope.py`). In the model's own frame the harmonic's band is
u = |a_n| (1 + m(t)) e^{i d(t)} + noise: the in-phase part carries a stochastic amplitude modulation m(t), the
quadrature part a phase error d(t) of this harmonic relative to the shared grid phase. Each channel (AM, PM) is an
Ornstein-Uhlenbeck term plus a damped oscillator, a linear-Gaussian state-space model estimated by a Kalman filter
and RTS smoother. With `envelope = "auto"` (default) every tracked harmonic and channel is tested on every fit:
hyperparameters by maximum likelihood (Whittle likelihood of the channel's periodogram, ~1 s per channel), and the
channel is kept only if (a) it beats white noise by Delta lnL > 50 and (b) with those hyperparameters the smoother,
run with 8 s gaps every 64 s held out, predicts at least 5 % of the in-gap excess power at 2 standard errors (the
scatter over gaps). (b) is what rejects a broadband modulation the likelihood likes but that has no predictable
structure (H1 120 Hz: Delta lnL 70, held-out gain -1 +- 1 %). On GW150914 only L1 60 Hz passes (AM: Delta lnL 1051,
gain 26 +- 5 %; PM: 759, 18 +- 9 %; oscillator at 0.221 / 0.210 Hz, Q 5.3 / 4.5, 6.8 % / 0.036 rad rms); every
H1 harmonic and L1 120/180 Hz are rejected, so H1 is v1.2 plus the edge fix. A later driver pass starts the
optimiser from the previous state's hyperparameters. Fixed hyperparameters can be given instead
(`envelope = {ifo: {n: {"am": {...}, "pm": {...}}}}`), or `None` to switch it off.

What is subtracted is not the smoother mean (that would leave a hole of depth W = S/(S+N) where the line is strong:
the residual spectrum would be (1 - W) N) but the "square-root Wiener" estimate G c with
G = 1 - sqrt(N/S_c) applied to the complex channel c = AM + i PM, S_c its own hour-averaged two-sided Welch spectrum
(two-sided because AM and PM are correlated, so the two sidebands differ). Then the residual spectrum is
|1 - G|^2 S_c = N: flat at the noise floor. Samples the tracker does not use (protected window, fades, ends) are
filled with the smoother's prediction before G is applied, so no protected sample enters. The term added to the
template is Re[a_n e^{i n (phi + 2 pi 60 t)} ((1 + m) e^{i d} - 1)]; `MainsComponent.envelope_part` returns it alone.

Caveat, the "filtered copy": G c is a linear filter of the data (plus noise), not an estimate of the modulation
alone. Where the modulation dominates (G ~ 1) it is essentially the data; where it is weak it is a shrunken copy that
still carries a fraction G of the noise in the 60 +- 0.45 Hz band. So the envelope term of the template is "the part
of the data in that band we attribute to the mains modulation", including a share of the noise that the
decomposition d = noise models + signal + residual moves from the residual into the mains template. The residual
keeps the right spectrum (N), but it is not the true noise realisation: it is a noise-like series with that
spectrum, (1 - G) applied to modulation + noise. Consequences: (1) the template is not a mains-only waveform (do not
read the envelope term as the physical modulation; the smoother mean `flatten=False` is the best estimate of that);
(2) for any signal that is outside the protected window and inside the 60 +- 0.45 Hz band, a fraction of up to G of
its in-band amplitude is absorbed (quantified below); (3) inside the protected window nothing is read: the term there
is the smoother's prediction filtered by G.

Inside a protected window the template is extrapolated on the tracked phase, whose uncertainty is amplified
n-fold at harmonic n. Each template-only term is therefore multiplied by exp(-n^2 sigma_phi(t)^2 / 2)
(sigma_phi = `phi_std`, the posterior phase std), which costs nothing where the phase is well known. Tested:
for a 32 s window (on seeds where the fit keeps the harmonic) the residual power at a high harmonic inside it is within 15% of the v1.1 (no extra harmonics)
value, against a factor 2.2-2.4 without the shrinkage. Spline coupling bases that collapse to the same knots on
a short segment are deduplicated. `footprint(ifo, fs=None)` lists harmonics 1-3 and 4-20 (the maximum set: which
extra harmonics are kept depends on the fit); with `fs` given, bands at or above Nyquist are dropped.

## Parameters
Settings (per detector where noted): `sigma`, `ell`, `slow` (per detector); `band` (50, 190) Hz,
`bandwidth` 2 Hz, `knot_spacing` 64 s, `harmonics` (1, 2, 3), `fade` 0.5 s, `extra_harmonics` 4-20,
`extra_alpha` 0.01, `cv_block` 16 s, `envelope` ("auto", None, or per detector {ifo: "auto" | None |
{n: {"am": {...}, "pm": {...}}}} with `ss`, `ts` (OU rms, time), `so`, `f0`, `Q` (oscillator rms, frequency,
quality), `kappa` (noise level / side-band noise)), `envelope_harmonics` (1, 2, 3), `envelope_gate`
{min_dlnl 50, min_gain 0.05, z 2}. `envelope.ml_hyperparameters` maximises the exact Kalman likelihood instead
(~100x slower; same values within their scatter on GW150914). The envelopes are stored in `state.params["envelope"]`
({n: {t, m, d, params}}) and the gate statistics in `state.params["envelope_gate"]` ({n: {channel: (Delta lnL, held-out
gain, its standard error)}}). `calibrate` tunes only the tracker prior. The template-only fits are stored in `state.params["extra"]`
(`HarmonicFit`: n, basis, coefficients, p-value, CV gain, nuisance amplitude). Settings for a detector with no entry raise
`KeyError`. The fitted state is a `MainsTrack` (phase, frequency, couplings, log-likelihood).

## Fitting method
`fit` first zero-fills the protected samples and fades the usable samples next to them to zero with a
raised-cosine ramp of `fade` seconds. Then it band-limits the strain to `band` (FFT mask with a 2 s end taper; v1.2
used `overtone.dsp.bandlimit`, whose `tukey(n, 0.1)` scales the strain down over 192 s at each end of an hour, so
the tracker lost the phase there and the first/last minute kept up to 114 Hz-eq of H1 60 Hz) and runs the witness-free
extended Kalman filter and RTS smoother alternated with least-squares coupling refits (`track_mains`). The
zero-fill comes before any filtering because the sharp 2 Hz bands spread whatever sits in the protected window
over many seconds (1/t tails): the protected samples cannot influence the fit at all. The fade is needed
because a hard edge on the strain, whose low-frequency noise is large, is a step that leaks into the line
bands in the same way (on GW150914 a hard zero-fill raised the L1 180 Hz residual excess from 1.9 to 5.2).
Decimated samples whose 1/bandwidth window touches the protected or faded samples are neither filtered nor
used for the couplings. The couplings fitted on the band-limited data are not those of the raw strain (the
band-limiting mask is far from flat over 50-190 Hz), so with the phase held fixed they are refitted on the
raw strain, again zero-filled and faded, with the same samples excluded. The template is still evaluated
across the protected window. `calibrate` maximises the summed log-likelihood over `log(sigma, ell, slow)`
with Nelder-Mead (2 refit iterations, data prepared as in `fit`), one detector at a time.

## Evidence
- Witness-free phase versus magnetometer: 0.0065 rad (H1), 0.027 rad (L1).
- Lines removed to 0.8-1.6x the noise floor on GW170814.
- GW150914, full 3840 s event in `Notebooks/smart_filters.ipynb`, line excess on the raw strain (residual after
  all components), v1.3: H1 60 Hz 2903 -> 1.03, 120 Hz 65 -> 1.87, 180 Hz 63 -> 1.06; L1 60 Hz 651 -> 1.10,
  180 Hz 1162 -> 1.15 (v1.2: 1.36, 1.90, 1.15; 4.10, 1.90; L1 has no 120 Hz line). Measured on the strain
  band-limited to 50-190 Hz, as in the research (notebook 5, commit `54e547a`): H1 60 Hz 2983 -> 1.06, L1 180 Hz
  1032 -> 1.00. L1 mean power in 60 +- 0.3 Hz over the 57-58.5 / 61.5-63 Hz floor (64 s spectrogram, hour mean):
  raw 328, without the envelope term 4.37, v1.3 1.11. Figures of merit (64 s Welch without +-30 s around the
  merger, v1.3 against the same run with the envelope term added back): L1 sigma(36+36) +0.155 % (median) /
  +0.145 % (mean), BNS range 61.40 -> 61.51 Mpc (median) / 60.92 -> 61.02 Mpc (mean); 59.7-60.3 Hz mean PSD over
  that floor 4.07 -> 1.07; H1 unchanged. Mains fit time ~12 s per detector and pass (about 6 s more than v1.2,
  mostly the envelope test). The band-limited
  measure reads lower because the band-limiting mask changes the local noise floor around the lines.
- Template-only harmonics (docs/research/2026-12-24-mains-harmonics.md): L1 300 Hz 34.7 -> 1.14, 420 Hz
  3.2 -> 1.01, 240/360/540 Hz 1.5-1.6 -> 1.03; H1 300 Hz 3.4 -> 1.07. Kept: H1 n = 4-9, 15, 16, 18; L1
  n = 4-16, 18, 20. sigma(36+36) +0.001 % (H1), +0.009 % (L1). Hard-edged burst in the protected window: template
  identical to the bit.
- v1.3 edge fix (docs/research/2026-12-24-uniform-r2b.md): line residue in the first + last 64 s (Hz-eq s) H1 60 Hz
  710 -> 1, H1 180 Hz 202 -> 33, L1 180 Hz 1294 -> 28 (mid-segment level per 64 s: 12 / 1 / 13); unchanged elsewhere.
- v1.3 L1 60 Hz envelope (research numbers, docs/research/2026-12-24-uniform-r2b.md): 64 s hour-mean excess at the
  carrier 0.40 -> -0.02, sidebands 0.39 / 0.53 -> -0.02 / 0.01 Hz-eq; mean PSD in 59.7-60.3 Hz / reference
  (57-58.5, 61.5-63 Hz) 4.1-4.6 -> 0.87-0.91; held-out 8 s gaps 1.20 -> 0.73 Hz-eq; slow (3-60 mHz) phase error
  0.28 -> 0.01 Hz-eq. The slow phase error is a differential phase of the 60 Hz line against 180 Hz (0.045 rad rms
  on 16-300 s scales; the shared tracker follows 180 Hz), not mis-tuned process noise (an ML retune of the wobble
  prior changes the likelihood by 0.4). sigma(36+36) +0.25 %, BNS range 61.29 -> 61.46 Mpc (L1). The integrated
  "auto" fit (Whittle ML + gate) gives a template within 0.5 % (rms) of the research fit with fixed hyperparameters;
  H1 identical to 2e-12. Notebook numbers: `Notebooks/smart_filters.ipynb`, mains v1.3 section.
- Signal safety. (1) Protected window: hard-edged x1000 burst at a sideband frequency inside it, seeds 0-2, auto
  envelope active: full state (including ML hyperparameters and gate statistics) and template identical to the bit
  (`tests/test_envelope.py`). (2) Signal outside the window: a GW150914-like chirp (Newtonian, Mc 30 Msun, 20-300
  Hz, peak strain 1e-21; 7.5 % of its whitened SNR^2 lies in 55-65 Hz) injected into L1 with its merger 5.0 s,
  4.6 s (its last 0.4 s in the fade) before the window start, 1.6 s after the window end, 60 s before and 300 s
  after the merger. Fraction of the chirp's whitened SNR^2 the mains template absorbs (projection of the template
  change onto the chirp): v1.3 5.1e-4, 3.2e-4, 1.6e-6, -5.8e-4 / 2.0e-4 (x1 / x10), 6.9e-4; v1.2-like (envelope off)
  4.5e-5, 1.7e-5, -2e-7, 2.8e-5, 3.5e-5. Within 55-65 Hz v1.3 absorbs 0.4-0.9 % of the chirp's in-band amplitude
  (v1.2 < 2e-5). Linear in the signal: the same fractions at 10x the amplitude. So v1.3 takes 10-20x more of a nearby
  chirp than v1.2, but less than 0.07 % of its SNR^2 (SNR loss < 0.04 %), and nothing of a signal inside the
  protected window. The template also depends on the data through the ML hyperparameters (Nelder-Mead), so adding
  any small signal changes the envelope term slightly everywhere (e.g. merger 60 s before: an uncorrelated change of
  1.9x the chirp's whitened SNR^2 at 1e-21, 0.019x at 1e-20, i.e. a fixed absolute size, from the hyperparameters
  moving by ~2 %); it does not project onto the signal.
- Known gaps: the envelope filter G is time-invariant (hour-averaged), so in hours where the modulation strength
  changes it over-/under-subtracts locally (median PSD at 59.9-60.1 Hz 0.74 of the reference, mean 0.87). A strain
  witness (0.04-0.45 Hz) explains 15-17 % of the AM out of fold but adds only ~2 % on top of the stochastic model and
  needs in-painting across the protected window; it is not used. The ML AM random-walk time sits on its 1 s lower
  bound on GW150914 (the AM has a white-ish part up to ~0.15 Hz); it affects only the smoother's fill, not G.
  Other users of `overtone.dsp.bandlimit`/`baseband` keep the default tukey(n, 0.1) taper: on GW150914 their line
  residue in the first/last 64 s matches nearby control frequencies (calibration, comb, response: ratio to
  mid-hour 0.4-2.4, controls 0.5-2.0), against 9-33x (H1 60/180 Hz) and 20-21x (L1 180 Hz) for v1.2 mains, so
  only mains needed the short taper (`bandlimit(..., taper=2.0)`).

## References
Research history in commit `54e547a`: `Notebooks/04_mains_wobble.ipynb`,
`Notebooks/05_kalman_mains_tracker.ipynb`.
