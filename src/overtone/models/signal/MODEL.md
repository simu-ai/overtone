---
name: signal
stage: research
kind: signal
version: 1.1
---

# Signal model

## Source (physics)
The gravitational wave from a compact-binary coalescence. Both detectors see the same waveform, up to a
per-detector complex amplitude (antenna pattern, polarisation, phase) and an arrival-time difference of at
most the light travel time between the sites (10 ms for H1-L1).

## Model
One aligned-spin template (`IMRPhenomD`, from `f_lower` 20 Hz) with component masses `(m1, m2)` shared by
all detectors. Per detector: a complex amplitude (the complex matched-filter SNR times the unit-sigma
template) and a peak time, with `|t_i - t_ref| <= max_delay` (10 ms) against the first detector.

## Parameters
Settings: `approximant` "IMRPhenomD", `f_lower` 20 Hz, `window` (-32, 32) s around the event GPS,
`psd_span` 512 s, `mass_grid` ((30, 46, 1), (24, 42, 1)) Msun as (start, stop, step) with m2 <= m1,
`max_delay` 0.010 s. State per detector: `SignalState` (m1, m2, complex `snr`, `t_peak` and `w_start` in s
from the segment start, the aligned scaled `waveform`, and the `psd`).

## Fitting method
`fit_event` only (the fit is joint, so `fit` raises `NotImplementedError`). The data in `window` is
high-passed at 15 Hz and matched-filtered as in notebook 2 (commit 54e547a).
- **PSD, once per run.** Welch (4 s) on `psd_span` s ending 16 s before the protected window, then
  `inverse_spectrum_truncation`. When the segment holds less than 16 s of that span (short synthetic
  segments), the PSD is the duration-weighted mean over the segment's unprotected stretches. Later passes
  reuse the PSD from `previous`.
- **PSD floor (v1.1).** Each Welch PSD is floored at 0.8 × its running median over 4 Hz before use. A noise model that
  over-subtracts a line (a notch below the floor in the line core of the residual) must not make the matched filter
  trust those bins more than the noise floor. On real data this matters most when a signal analysis keeps lines in
  its data but takes the PSD from cleaned data: a quick-look ringdown study
  (`docs/research/2026-12-24-ringdown.md`) found amplitude biases of +3.4σ (H1) and +11σ (L1) then. A 512 s, 4 s
  median-Welch bin scatters by ~7 %, so 0.8 (3σ) only catches real notches.
- **Masses, once per run.** First pass: grid search maximising the joint network statistic. Later passes keep
  the masses from `previous`. Why fixed: with a free waveform, the fit could absorb a real deviation from the
  template (exactly what the residual is meant to show), and the backfitting loop could trade structure
  between the signal and the noise components.
- **Joint peak.** Maximise `sum_i |z_i(t_i)|^2` with `|t_i - t_ref| <= max_delay`, not each detector alone.
- The signal is not a noise component: it fits inside the protected window, where the merger is.

## Evidence
- Synthetic: 36+36 Msun injection in white noise, SNR 20 (H1) and 15 (L1, +7 ms, sign flipped) is recovered
  (masses on the coarse 2 Msun grid, |SNR| within 10%, delay within 1 ms).
- On the coarse grid at network SNR 25, (38, 34) and (36, 36) are indistinguishable (same total mass, chirp
  mass 0.2% apart); at 10x the loudness the exact point wins.
- With a short PSD stretch (the ~60 s synthetic fallback) the recovered |SNR| runs a few percent high, because
  1/PSD from few Welch averages is biased high. The 512 s span used on real data makes this negligible.
- GW150914, full 3840 s event: 36+36 Msun, |SNR| 19.95 (H1) and 13.56 (L1), L1 7.1 ms ahead of H1,
  matching notebook 2 of commit 54e547a (19.6 / 13.9). First pass about 47 s; later passes 0.4 s.

## Future work
Extra signal pieces (ringdown overtones, deviations) on top of the fixed template.

## References
Matched-filter research in commit `54e547a`: `Notebooks/02_processing_steps.ipynb`.
