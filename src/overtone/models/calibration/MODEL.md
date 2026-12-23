---
name: calibration
stage: research
kind: noise
version: 1.0
---

# Calibration model

## Source (physics)
Deliberately driven actuation lines (photon-calibrator and electrostatic-drive lines) at fixed frequencies,
locked to a common oscillator. A fixed frequency and steady amplitude is therefore the physical model.
O1 lines: H1 35.9, 36.7, 331.9, 1083.7 Hz; L1 34.7, 35.3, 331.3, 1083.1 Hz.

## Model
Each line is `Re[A exp(2 pi i f t)]` with constant complex amplitude `A` and frequency `f`.

## Parameters
Settings: `frequencies` (per detector), `search_halfwidth` (0.02 Hz), `band_halfwidth` (1.0 Hz).
State: `CalibrationState.lines`, a list of `(f, A)`.

## Fitting method
Protected samples are zero-filled first. Per line: take the complex baseband `z` of f0 +- `band_halfwidth`
(centred on f0, so the gain is ~1 near the line), decimate it to `4 * band_halfwidth` Hz, and maximise
`|sum z_k exp(-2 pi i (f - f0) t_k)|` over the unprotected decimated samples on a 401-point grid of
+-`search_halfwidth`, with parabolic refinement (about 1.5 s per line on an hour of 4 kHz data; the full-rate
sum took about 70 s per line and found the same peak). The complex amplitude is then least-squared at the
full rate on the band-passed data, using unprotected samples away from the tapered segment ends.

## Evidence
Synthetic recovery tests only. Open question for research: is the amplitude really steady over an hour?
Check the envelope.

## References
