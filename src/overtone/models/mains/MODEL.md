---
name: mains
stage: fit
kind: noise
version: 1.4.1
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
hyperparameters by maximum likelihood (Whittle likelihood of the channel's periodogram, restarted until stable, 1-3 s per channel), and the
harmonic is kept only if (a) a channel beats white noise by Delta lnL > 50 (a candidate) and (b) with those
hyperparameters the smoother, run with 8 s gaps every 64 s held out, predicts at least 5 % of the in-gap excess power
of the candidates pooled (one carrier), at 2 standard errors (the scatter over gaps); each candidate with a positive
held-out gain of its own is kept. The thresholds are chosen, not derived: on noise-only channels (review, 144 channel
tests on synthetic and real off-line data) the largest Delta lnL was 7.5, and the held-out test alone false-passes
~3 % of the time. (b) rejects a broadband modulation the likelihood likes but that has no predictable structure
(H1 120 Hz: Delta lnL 111, held-out gain -1 +- 1 %). On GW150914 only L1 60 Hz passes (AM: Delta lnL 1069, gain
30 +- 6 %; PM: 759, 18 +- 9 %; oscillator at 0.220 / 0.210 Hz, Q 5.3 / 4.5, 6.9 % / 0.036 rad rms); the PM
channel's own gain is only 2.0 standard errors, so it gets in through the pooled test and could flip on another
segment. Every H1 harmonic and L1 120/180 Hz are rejected, so H1 is v1.2 plus the edge fix. The optimiser always
starts from fixed values and restarts Nelder-Mead at its optimum until the likelihood stops improving; the fit does not
read the previous pass's state, so a refit from scratch equals the driver's result. Fixed hyperparameters can be
given instead (`envelope = {ifo: {n: {"am": {...}, "pm": {...}}}}`).

**Switch:** `envelope = "off"` (or None; per detector `{"L1": "off"}`) gives exactly v1.2 plus the edge fix. Use it
for any analysis that needs full sensitivity near the mains lines (see "Signal absorption" below).

What is subtracted is not the smoother mean (that would leave a hole of depth W = S/(S+N) where the line is strong:
the residual spectrum would be (1 - W) N) but the "square-root Wiener" estimate G c with
G = 1 - sqrt(N/S_c) applied to the complex channel c = AM + i PM, S_c its own hour-averaged two-sided Welch spectrum
(two-sided because AM and PM are correlated, so the two sidebands differ). Then the residual spectrum is
|1 - G|^2 S_c = N: flat at the noise floor. G is capped by the fitted model's own Wiener gain,
G <= W_m = S_m / (S_m + N) with S_m the OU + oscillator spectrum of the kept channels, and G = 0 where S_m < 0.1 N:
excess in the channel band (+-1 Hz) that the envelope model does not describe (another line, a bump in the floor) is
left alone. The filter is applied with zero-padding to twice the length (no wrap-around of the hour's ends). Samples the tracker does not use (protected window, fades, ends) are
filled with the smoother's prediction before G is applied, so no protected sample enters. The term added to the
template is Re[a_n e^{i n (phi + 2 pi 60 t)} ((1 + m) e^{i d} - 1)]; `MainsComponent.envelope_part` returns it alone.
The state stores G (`state.params["envelope"][n]["transfer"]` = (offset in Hz, G)) and
`MainsComponent.transfer(state)` returns {n: (frequency in Hz, 1 - G)}: the residual's amplitude response near the
harmonic, for downstream analyses.

Caveat, the "filtered copy": G c is a linear filter of the data (plus noise), not an estimate of the modulation
alone. Where the modulation dominates (G ~ 1) it is essentially the data; where it is weak it is a shrunken copy that
still carries a fraction G of the noise in the 60 +- 0.45 Hz band. So the envelope term of the template is "the part
of the data in that band we attribute to the mains modulation", including a share of the noise that the
decomposition d = noise models + signal + residual moves from the residual into the mains template. The residual
keeps the right spectrum (N), but it is not the true noise realisation: it is a noise-like series with that
spectrum, (1 - G) applied to modulation + noise. Consequences: (1) the template is not a mains-only waveform (do not
read the envelope term as the physical modulation; the smoother mean `flatten=False` is the best estimate of that);
(2) for any signal that is outside the protected window and inside the band where G > 0, a fraction of up to G of
its in-band amplitude is absorbed (quantified below); (3) inside the protected window nothing is read: the term there
is the smoother's prediction filtered by G; (4) the residual in that band is not noise: at the sideband peaks
(S_c ~ 10 N) about 90 % of its power (W = 1 - N/S_c) is still mains modulation, only scaled to the floor level
("whitened"). Its spectrum is right; its content is not the detector noise.

Signal absorption (reduced-sensitivity band). With the envelope on, L1 ~59.6-60.4 Hz is a reduced-sensitivity band:
the residual responds to anything there with amplitude 1 - G (`transfer`). Measured on GW150914 L1 (review), SNR-10
sine-Gaussians injected outside the protected window, fraction of the signal's amplitude the mains template takes
(projection of the template change onto the signal):

| signal | v1.2 (envelope off) | v1.3 uncapped G | v1.3 (capped G) | smoother mean |
|---|---|---|---|---|
| 59.79 Hz, tau 2 s | 0.5 % | 41 % | 40 % | 56 % |
| 60.00 Hz, tau 2 s | 7 % | 46 % | 46 % | 70 % |
| 60.21 Hz, tau 2 s | 0.6 % | 41 % | 41 % | 58 % |
| 59.79 Hz, tau 8 s | 0.2 % | 60 % | 60 % | 83 % |
| 59.79 Hz, tau 0.5 s | 3 % | 31 % | 29 % | 39 % |
| 59.50 Hz, tau 2 s | 0.01 % | 16 % | 9.8 % | 14 % |

A long narrowband signal at the sidebands loses up to ~60 % of its amplitude; a chirp crossing the band loses little
(below: < 0.1 % of its SNR^2) because it spends only ~0.01 s there.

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
{n: {"am": {...}, "pm": {...}}}}; "off" = None) with `ss`, `ts` (OU rms, time), `so`, `f0`, `Q` (oscillator rms, frequency,
quality), `kappa` (noise level / side-band noise)), `envelope_harmonics` (1, 2, 3), `envelope_gate`
{min_dlnl 50, min_gain 0.05, z 2}. `envelope.ml_hyperparameters` maximises the exact Kalman likelihood instead
(~100x slower; same values within their scatter on GW150914). The envelopes are stored in `state.params["envelope"]`
({n: {t, m, d, params, transfer}}) and the gate statistics in `state.params["envelope_gate"]` ({n: {channel: (Delta lnL, held-out
gain, its standard error)}}). `calibrate` tunes only the tracker prior. The template-only fits are stored in `state.params["extra"]`
(`HarmonicFit`: n, basis, coefficients, p-value, CV gain, nuisance amplitude). Settings for a detector with no entry raise
`KeyError`. The fitted state is a `MainsTrack` (phase, frequency, couplings, log-likelihood).

**v1.4.1**: the envelope's stationary covariance falls back to the continuous Lyapunov equation when the discrete
one is singular (a maximum-likelihood time scale ~1e18 s made GW190421_213856 crash); runs that worked are unchanged.

**Presence gate (v1.4)**: `presence` {min_snr2 20, half 0.15 Hz} (None: always track, v1.3). Before tracking, the
gate measures the 60 Hz line on the faded data (protected samples zeroed): excess = in-band power within 60 ± half
Hz over the floor 1–3 Hz away (16 s Welch, `dsp.line_excess`), and rho² = (excess − 1) · 2 half · ell, the line's
power SNR over one correlation time of the detector's wobble prior. Below min_snr2 = 20 (phase error per ell above
~1/sqrt(20) = 0.22 rad) the tracker follows noise; the state is then empty (`harmonics` = (), zero template, no
extra harmonics, `occupied` = ()), and `state.params["presence"]` holds the statistic either way. `occupied(state)`
gives the bands other line searches must leave alone: ±1 Hz around the tracked harmonics, ±(0.1 + 0.02 n) Hz
around the kept template-only ones.

Evidence (multi-event run, docs/research/2026-12-23-multi-event.md): with v1.3 the H1 mains of GW170104,
GW170814 and GW190521 (raw 60 Hz excess 3.9, 1.4, 2.1; rho² 17, 2.2, 6.4) never converged (template change
0.2–0.9 per pass); the L1 mains of GW170814 (excess 3.9, rho² 28) and GW190521 (3.35, rho² 23) converged and
removed their line. The threshold 20 separates these five detector-events, but it is set on them (chosen, not
derived): between rho² 17 and 23 the gate decides on a handful of cases. O1 lines are far above it (excess
400–3200).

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
  merger, v1.3 against the same run with the envelope term added back): L1 sigma(36+36) +0.129 % (median) /
  +0.121 % (mean), BNS range 61.40 -> 61.49 Mpc (median) / 60.92 -> 61.01 Mpc (mean); 59.7-60.3 Hz mean PSD over
  that floor 4.07 -> 1.07; L1 58.3-59.7 Hz floor (not modulation) 1.57 (raw 1.65; 1.45 before G was capped);
  H1 unchanged. Mains fit time 18-23 s per detector and pass (v1.2 ~6 s; the envelope test with restarted ML). The band-limited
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
  "auto" fit (Whittle ML + gate, capped G) gives a template within 1.2 % (rms) of the research fit with fixed hyperparameters;
  H1 identical to 2e-12. Notebook numbers: `Notebooks/smart_filters.ipynb`, mains v1.3 section.
- Signal safety. (1) Protected window: hard-edged x1000 burst at a sideband frequency inside it, seeds 0-2, auto
  envelope active: full state (including ML hyperparameters and gate statistics) and template identical to the bit
  (`tests/test_envelope.py`). The presence gate (v1.4) reads the faded data only: a x1000 burst on the 60 Hz line
  inside the window leaves its statistic and decision bit-identical, for an absent and a present line
  (`tests/test_presence.py`; in a backfitting run with calibration and the resonance census: `tests/test_generic_burst.py`).
  (2) Signal outside the window: a GW150914-like chirp (Newtonian, Mc 30 Msun, 20-300
  Hz, peak strain 1e-21; 7.5 % of its whitened SNR^2 lies in 55-65 Hz) injected into L1 with its merger 5.0 s,
  4.6 s (its last 0.4 s in the fade) before the window start, 1.6 s after the window end, 60 s before and 300 s
  after the merger. Fraction of the chirp's whitened SNR^2 the mains template absorbs (projection of the template
  change onto the chirp), v1.3 with the capped G (x1 / x10 amplitude): 2.8e-4 / 1.9e-4, 1.6e-4 / 1.7e-4,
  -2e-5 / -1e-5, 2.9e-4 / 2.9e-4, 2.8e-4 / 2.7e-4; v1.2-like (envelope off) 4.5e-5, 1.7e-5, -2e-7, 2.8e-5, 3.5e-5.
  Within 55-65 Hz v1.3 absorbs 0.2-0.35 % of the chirp's in-band amplitude (v1.2 < 2e-5). So v1.3 takes ~10x more of
  a nearby chirp than v1.2, but < 0.03 % of its SNR^2, and nothing of a signal inside the protected window. A chirp
  is safe because it crosses the reduced-sensitivity band in ~0.01 s; a long narrowband signal there is not (table
  above). The template depends on the data also through the ML hyperparameters; with the restarted optimiser the
  total template change stays below 3.5e-4 of the chirp's SNR^2 at 1e-21 (2.5e-3 at 1e-20, merger 5 s before the
  window) and does not project onto the signal (before the restarts: up to 1.9x, from optimiser jitter).
- Follow-up (review item 6): the gate's white-noise reference is not nested with the model (kappa is free in both;
  a nested reference with kappa fixed to the side-band noise, and a bound on kappa, would make Delta lnL a proper
  likelihood ratio).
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
