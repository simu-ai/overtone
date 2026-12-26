---
name: signal
stage: research
kind: signal
version: 1.3.1
---

# Signal model

## Source (physics)
The gravitational wave from a compact-binary coalescence. Both detectors see the same waveform, up to a
per-detector complex amplitude (antenna pattern, polarisation, phase) and an arrival-time difference of at
most the light travel time between the sites (10 ms for H1-L1).

## Model
One aligned-spin template (`IMRPhenomD`, from `f_lower` 20 Hz) with component masses `(m1, m2)` and equal aligned
spins `chi1z = chi2z = chi` (so `chi_eff = chi`; v1.3, before: non-spinning) shared by all detectors. Per detector: a complex amplitude (the complex matched-filter SNR times the unit-sigma
template) and a peak time, with `|t_i - t_ref| <= max_delay` (10 ms) against the first detector.

## Parameters
Settings: `approximant` "IMRPhenomD", `f_lower` 20 Hz, `window` (-32, 32) s around the event GPS,
`psd_span` 512 s, `mass_grid` "auto" (v1.2 default; before: ((30, 46, 1), (24, 42, 1)) Msun, the GW150914 prior,
still accepted as (start, stop, step) with m2 <= m1): coarse detector-frame chirp mass 4–150 Msun (factor 1.04)
x q in {1, 0.8, 0.6, 0.45, 0.3, 0.2} at chi = 0, then (v1.3, `spin_grid` (−0.3, 0.6, 0.1), equal aligned spins)
every chi of the grid x chirp mass ±8 % of the coarse best in 2 % steps x q in {1, 0.85, 0.7, 0.55, 0.4, 0.3, 0.2,
0.12}, then a refinement about the best point: chirp mass ±2 % in 0.5 %, q ±0.1 in 0.05, chi ±0.06 in 0.03
(q >= 0.08, |chi| <= 0.95). `spin_grid` None gives v1.2: ±3 % in 0.5 % steps x q >= 0.15 in 0.05 steps, chi = 0.
An explicit mass grid is searched x `spin_grid`, then chi refined at the best masses. `max_delay` 0.010 s.
The approximant must take aligned spins (IMRPhenomD, IMRPhenomXAS, SEOBNRv4_opt).

**Protected window (v1.2, `protect_window(mc_det)`).** The window must cover the signal's in-band duration, and it
must be decided before any noise fit, so that no noise fit depends on the window's data. `protect_window` gives
(−max(4, 1.1 tau(15 Hz) + 0.5), +1) s, tau the Newtonian time to merger from 15 Hz (the lowest frequency any noise
model fits, the signal's high-pass) for the detector-frame chirp mass. The pipeline (`overtone.pipeline.protect_for`)
takes the chirp mass from the catalogue (GWTC-2.1 medians x (1 + z)); for an unknown event, the lightest chirp mass of
the auto search (4 Msun: −52 s). GW150914, GW170104, GW170814, GW190521: −4 s (tau(15 Hz) 1.6, 2.1, 1.9, 0.2 s);
GW151226 (Mc_det 9.8): −12.1 s (tau 10.6 s; it was −4 s, so its first ~6 s from 15 Hz were visible to the noise
fits). The signal's data `window` is widened to start 8 s before the protected window when needed. State per detector: `SignalState` (m1, m2, complex `snr`, `t_peak` and `w_start` in s
from the segment start, the aligned scaled `waveform`, the `psd`, and `chi`, v1.3; runs saved before read chi = 0).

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
- **Masses and spin, once per run.** First pass: grid search maximising the joint network statistic. Later passes keep
  the masses and chi from `previous`. Each template is generated once and shared by the detectors.
- **Why spins (v1.3).** The non-spinning template left signal in the residual of the spinning, unequal-mass GW151226
  (`docs/research/2026-12-24-delaysign.md`): its best non-spinning point 11+11 Msun took Delta rho^2 ~ 28 (19 %) less
  of the signal than a spinning one, and the L1 envelope's mismatch picked the wrong cycle, flipping the sign of the
  H1-L1 delay. For residual stacking that leftover is a merger-correlated fake deviation. Mass ratio and spin are
  degenerate, so q is searched again at every chi. Equal aligned spins are one parameter (chi_eff); the individual
  spins and precession are not measured. The price: two more free parameters absorb a little more noise
  (a few units of rho^2 on average) into the template at the merger. Why fixed: with a free waveform, the fit could absorb a real deviation from the
  template (exactly what the residual is meant to show), and the backfitting loop could trade structure
  between the signal and the noise components.
- **Joint peak.** Maximise `sum_i |z_i(t_i)|^2` with `|t_i - t_ref| <= max_delay`, not each detector alone.
- The signal is not a noise component: it fits inside the protected window, where the merger is.

- **v1.3.1 (robustness, batch2).** The one-off PSD falls back to the unprotected stretches when a cropped span
  starts inside the 16 s PSD gap (before: an empty series raised; GW190725_174728 and three O4a events). A template
  longer than the data window (light binaries from f_lower 20 Hz, e.g. GW230627_015337, M_c,det 6.4 Msun) keeps its
  last samples, the merger end, with a 1 s sin² taper at the new start (before: ValueError). Runs that worked are
  unchanged.

## Evidence
- Synthetic: 36+36 Msun injection in white noise, SNR 20 (H1) and 15 (L1, +7 ms, sign flipped) is recovered
  (masses on the coarse 2 Msun grid, |SNR| within 10%, delay within 1 ms).
- On the coarse grid at network SNR 25, (38, 34) and (36, 36) are indistinguishable (same total mass, chirp
  mass 0.2% apart); at 10x the loudness the exact point wins.
- With a short PSD stretch (the ~60 s synthetic fallback) the recovered |SNR| runs a few percent high, because
  1/PSD from few Welch averages is biased high. The 512 s span used on real data makes this negligible.
- Synthetic (v1.3): a 14+9 Msun, chi = 0.3 injection (SNR 20 / 15, H1 1.1 ms after L1) is recovered with
  |chi − 0.3| <= 0.15, chirp mass within 3 % and the delay sign and value (±0.5 ms), and takes > 5 more units of
  rho^2 than the best non-spinning fit; a 36+36 chi = 0 injection gives |chi| <= 0.15.
- GW151226 strain minus known noise, signal model alone: 13.9+9.0 Msun, chi 0.2, network SNR 13.4 (v1.2: 10.9+10.9,
  12.2), H1−L1 +0.98 ms (published +1.1; v1.2: −0.73). First pass 188 s single-threaded (v1.2 about 150 s).
  Five events with the whole pipeline: `docs/research/2026-12-23-multi-event.md`, "Spins".
- GW150914, full 3840 s event: 36+36 Msun, |SNR| 19.95 (H1) and 13.56 (L1), L1 7.1 ms ahead of H1,
  matching notebook 2 of commit 54e547a (19.6 / 13.9). First pass about 47 s; later passes 0.4 s.

## Future work
Extra signal pieces (ringdown overtones, deviations) on top of the fixed template.

## References
Matched-filter research in commit `54e547a`: `Notebooks/02_processing_steps.ipynb`.
