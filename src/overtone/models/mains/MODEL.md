---
name: mains
stage: fit
kind: noise
version: 1.1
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

## Parameters
Settings (per detector where noted): `sigma`, `ell`, `slow` (per detector); `band` (50, 190) Hz,
`bandwidth` 2 Hz, `knot_spacing` 64 s, `harmonics` (1, 2, 3), `fade` 0.5 s. Settings for a detector with no entry raise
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
- Known gap: L1 60 Hz stays at about 4.1 (3.4 band-limited), from +-0.2 Hz amplitude-modulation sidebands
  the model does not describe.

## References
Research history in commit `54e547a`: `Notebooks/04_mains_wobble.ipynb`,
`Notebooks/05_kalman_mains_tracker.ipynb`.
