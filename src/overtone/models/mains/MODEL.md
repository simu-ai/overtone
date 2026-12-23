---
name: mains
stage: fit
kind: noise
version: 1.2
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
`extra_alpha` 0.01, `cv_block` 16 s. The template-only fits are stored in `state.params["extra"]`
(`HarmonicFit`: n, basis, coefficients, p-value, CV gain, nuisance amplitude). Settings for a detector with no entry raise
`KeyError`. The fitted state is a `MainsTrack` (phase, frequency, couplings, log-likelihood).

## Fitting method
`fit` first zero-fills the protected samples and fades the usable samples next to them to zero with a
raised-cosine ramp of `fade` seconds. Then it band-limits the strain to `band` and runs the witness-free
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
  all components): H1 60 Hz 2903 -> 1.36, 120 Hz 65 -> 1.90, 180 Hz 63 -> 1.15; L1 60 Hz 651 -> 4.10,
  180 Hz 1162 -> 1.90 (L1 has no 120 Hz line). Measured on the strain band-limited to 50-190 Hz, as in the
  research (notebook 5, commit `54e547a`): H1 60 Hz 2983 -> 1.06, L1 180 Hz 1032 -> 1.01. The band-limited
  measure reads lower because the band-limiting mask changes the local noise floor around the lines.
- Template-only harmonics (docs/research/2026-12-24-mains-harmonics.md): L1 300 Hz 34.7 -> 1.14, 420 Hz
  3.2 -> 1.01, 240/360/540 Hz 1.5-1.6 -> 1.03; H1 300 Hz 3.4 -> 1.07. Kept: H1 n = 4-9, 15, 16, 18; L1
  n = 4-16, 18, 20. sigma(36+36) +0.001 % (H1), +0.009 % (L1). Hard-edged burst in the protected window: template
  identical to the bit.
- Known gap: L1 60 Hz stays at about 4.1 (3.4 band-limited), from +-0.2 Hz amplitude-modulation sidebands
  the model does not describe. They are a stochastic amplitude modulation (peak 0.204-0.226 Hz, Q ~ 3, 8 % rms),
  not a deterministic one; a carrier-locked fixed-frequency sideband model has negative cross-validated gain.

## References
Research history in commit `54e547a`: `Notebooks/04_mains_wobble.ipynb`,
`Notebooks/05_kalman_mains_tracker.ipynb`.
