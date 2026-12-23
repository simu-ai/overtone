---
name: mains
stage: fit
kind: noise
version: 1.0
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
`bandwidth` 2 Hz, `knot_spacing` 64 s, `harmonics` (1, 2, 3). Settings for a detector with no entry raise
`KeyError`. The fitted state is a `MainsTrack` (phase, frequency, couplings, log-likelihood).

## Fitting method
`fit` band-limits the strain to `band`, then runs the witness-free extended Kalman filter and RTS smoother
alternated with least-squares coupling refits (`track_mains`). Protected samples are excluded: decimated
samples whose 1/bandwidth window touches one are neither filtered nor used for the couplings. The template is
still evaluated across the protected window. `calibrate` maximises the summed log-likelihood over
`log(sigma, ell, slow)` with Nelder-Mead (2 refit iterations), one detector at a time.

## Evidence
- Witness-free phase versus magnetometer: 0.0065 rad (H1), 0.027 rad (L1).
- Lines removed to 0.8-1.6x the noise floor on GW170814.
- GW150914 (notebook 5): H1 60 Hz excess 2983 -> 1.07; L1 180 Hz 1032 -> 1.0.
- Known gap: L1 60 Hz stays at about 3.4, from +-0.2 Hz amplitude-modulation sidebands the model does not
  describe.

## References
Research history in commit `54e547a`: `Notebooks/04_mains_wobble.ipynb`,
`Notebooks/05_kalman_mains_tracker.ipynb`.
