---
name: calibration
stage: research
kind: noise
version: 1.2
---

# Calibration model

## Source (physics)
Deliberately driven actuation lines (photon-calibrator and electrostatic-drive lines) at fixed frequencies,
locked to a common oscillator. A fixed frequency and steady amplitude is therefore the physical model.

O1 lines (H1 / L1): x_T (ESD) 35.9 / 35.3, Pcal1 36.7 / 34.7, x_ctrl 37.3 / 33.7, Pcal2 331.9 / 331.3, and
Pcal 1083.7 / 1083.1 Hz.
- The x_ctrl lines (H1 37.3, L1 33.7 Hz) are new in v1.1. The residual-lines study
  (docs/research/2026-12-23-residual-lines.md) found them left in the residual. H1 37.3 Hz has ratio 67, and
  ratio 37–67 in all three O1 census hours (docs/research/2026-12-24-o1-census.md). L1 33.7 Hz has ratio 2–7
  and is fading.
- The x_ctrl lines are 40× (H1) and 400× (L1) weaker in h(t) than x_T: the reconstruction includes the control
  signal, so they survive only through response-model mismatch.

The detector's sensing gain wobbles by a small fraction g(t): 0.3 % rms in H1, ~0.8 % in L1
(docs/research/2026-12-24-gain-track.md). The `response` component estimates g(t). A line entering as mirror
displacement then carries A (1 + c g(t)), with c = 1/(1 + G(f)) for open-loop gain G:
- c ≈ 1 above ~300 Hz (Pcal2, 1083 Hz);
- near the ~35 Hz unity-gain frequency, c is complex and gain-peaked (|G| 1.5–2.1 at −130…−143° at L1 34.7 Hz);
- for the x_ctrl lines, c is huge: H1 37.3 Hz measured c = −33 + 6i, because the line moves by the full
  −δ/(1+G) of its injection while only ~3 % of it is left in h(t).

## Model
Each line is `Re[A (1 + c g_lp(t)) exp(2 pi i f t)]`, with constant complex amplitude `A`, frequency `f` and
complex coupling `c`. `g_lp` is the response g low-passed to 0.016 Hz (`COUPLING_LOWPASS`): fitting against the
fast g shrinks c through errors-in-variables. `c = 0` unless the line passes the shared-cause gate (below).
- With `c = 0` the term is exactly v1.0's `Re[A exp(2 pi i f t)]`.
- In the template, `g_lp` is interpolated from its grid to the samples (cubic) and held constant outside the grid.

## Parameters
Settings:
- `frequencies` (per detector), or "auto" (v1.2): the catalogue of the observing run containing the segment start
  (`CATALOGUE`, `run_of`): O1 and O2 the lines above (the O2 GWOSC strain has residues of exactly these lines:
  GW170104 / GW170814 H1 census z 3–73 at 35.9, 36.7, 37.3, 331.9 Hz; most of each line was removed in the release);
  O3 the O3 set as remembered (H1 15.6, 16.4, 17.1, 17.6, 410.3, 1083.7; L1 15.1, 15.7, 16.3, 17.1, 17.6, 434.9,
  1083.1 Hz), not verified against a document; outside O1–O3 the union of all catalogues. Every candidate is gated,
  so a wrong or absent catalogue entry costs nothing;
- `presence_alpha` (1e-3; v1.2): the presence gate. Per candidate, z = the largest bin of P / floor within
  f0 ± (`search_halfwidth` + 2 bins) of a 256 s Blackman–Harris Welch spectrum over fully usable segments of the
  faded data (duration / 4 on short segments); the floor is local, the median of P over 0.1–0.6 Hz from f0 corrected
  for the Gamma(K_eff) median bias. The line is fitted only if z exceeds the Gamma(K_eff) level of false-alarm
  probability presence_alpha over all candidates' searched bins (Bonferroni; z > 2.1 on an hour). A line that fails
  keeps `present=False`, amplitude 0, and is not fitted (no sinusoid fitted to noise). None: fit every line (v1.1).
  Why 256 s and a local floor: with the census's 64 s segments and 4 Hz running-median floor, O3 noise at 15–18 Hz
  (steep wall, non-stationary) gave z 1.5–2 at line-free catalogue frequencies and passed the 1.44 threshold. A
  steady line's z grows with the segment length (GW190521 H1 17.6 Hz: 3.5 / 8 / 32 at 64 / 256 / 1024 s; H1
  16.4 Hz 2.5 / 4.5 / 14.5), the noise's does not: weak residues of O3 calibration lines are present in the GWOSC
  strain (H1 15.6, 16.4, 17.6; L1 15.1, 15.7, 16.3, 17.1 Hz pass), 410.3/434.9/1083 Hz are absent;
- `occupied_halfwidth` (0.1 Hz): `occupied(state)` = ± this around each present line, the band the resonance census
  leaves to this component;
- `search_halfwidth` (0.02 Hz);
- `band_halfwidth` (1.0 Hz);
- `gain_aware` (True).

With `gain_aware` the component `requires = ("response",)`, so a run without an earlier `response` component
fails with a ValueError. The error names the fix: add `ResponseComponent()` first, or use
`CalibrationComponent({"gain_aware": False})`, which is v1.0's behaviour plus the two new lines.

State: `CalibrationState`:
- `lines`: a list of `CalibrationLine(frequency, amplitude, coupling, gate)`, where `gate` is the `GateResult`,
  or None without a response state;
- `gain_t`, `gain_g`: a copy of the low-passed g on the response grid, so the template needs nothing else.

## Fitting method
Protected samples are zero-filled first. Per line:
1. Take the complex baseband `z` of f0 ± `band_halfwidth`. It is centred on f0, so the gain is ~1 near the line.
2. Decimate `z` to `4 * band_halfwidth` Hz.
3. Maximise `|sum z_k exp(-2 pi i (f - f0) t_k)|` over the unprotected decimated samples on a 401-point grid of
   ±`search_halfwidth`, with parabolic refinement. This takes about 1.5 s per line on an hour of 4 kHz data; the
   full-rate sum took about 70 s per line and found the same peak.
4. Least-square the complex amplitude at the full rate on the band-passed data. Only unprotected samples away
   from the tapered segment ends (5 % each side) are used.

With a response state in `context` (gain-aware):
1. Low-pass g to 0.016 Hz on its own grid.
2. Interpolate g to the decimated baseband grid.
3. Run `overtone.modulation.coupling_gate` on the line's decimated baseband, shifted by `f - f0` so that the
   line sits at zero frequency. The gate fits `z ≈ a(t) (1 + c g(t))`, with `a` a Legendre polynomial of order 2.
   - Its null shifts g circularly over all non-zero shifts.
   - It requires a positive blocked cross-validated gain.
   - It refuses (fails) when g is too slow for the segment (2 L_g / T ≥ alpha = 0.05) or T < 128 s.
   - With g at 0.016 Hz that means segments of at least ~2400 s: about 20 % of 1200 s segments are refused.
4. The gate's samples are unprotected and away from the tapered ends. They are also more than
   `8 / band_halfwidth` s from any protected sample, where the band filter rings from the zero-fill.
5. A line that passes gets `c = gate.coupling`, and its amplitude is refitted with the modulated basis
   (c held fixed). A line that fails keeps `c = 0` and its v1.0 amplitude.

**Assumption:** calibration lines are driven at steady amplitude, so the gate's envelope order 2 is enough.
Envelope drift beyond order 2 costs the gate power: such a line would fail the gate and stay unmodulated.

Signal safety: the presence gate reads the zero-filled, faded data through Welch segments with no faded sample
(tested: a x1000 burst on a line inside the window leaves z and the decision bit-identical, `tests/test_presence.py`).
The zero-fill happens before any filtering, and g comes from the response component, which uses
no protected samples. So a hard-edged burst inside the protected window leaves every template bit-identical,
with and without the gain (tested).

## Evidence
- Synthetic recovery tests: frequency within 4 sigma of the Cramer-Rao bound, amplitude within 3 sigma, the new
  lines included.
- Without context, the fit is identical to v1.0 (tested against a verbatim copy).
- Gain-aware, synthetic (331.9 Hz, A/sigma = 2 at 2048 Hz, g 1 % rms in 0.003–0.012 Hz, 3840 s, seeds 0–4):
  - the gate passes with p = 0.005 (its floor at 200 shifts);
  - |c − 1| = 0.006–0.06;
  - the residual line excess (±0.05 Hz) drops from 2.5–4.0 to ~1.0.
  - Without modulation the gate fails on all 5 seeds (p 0.27–0.995).
- Real data: the research measured couplings for the calibration lines that match 1/(1+G)
  (docs/research/2026-12-24-gain-track.md).

## Known limits
- The gate needs long segments (≥ ~2400 s for 0.016 Hz g). On shorter segments every line keeps c = 0.
- c is fitted per segment. The research treats couplings as shared physical constants, but they are not yet
  pooled across runs.
- x_ctrl lines are weak and couple with a large c, so their gate decision may vary between segments.
- Open research question: the weak lines H1 37.3 and L1 33.7 Hz pass the gate with a large negative coupling
  (|c| ~ 45 and 84). On GW150914 this is reproducible, not leakage from neighbouring lines (same c with their
  modulated templates subtracted or a narrower band) and not chance (off-line false-pass 1-3 %; each half-hour
  passes alone with a consistent c; c known to ~30 %). It is not a simple gain coupling (|c| ~ 1): |c| rms(g)
  is 14 % (H1) and 29 % (L1) against 0.3-0.5 % for the strong lines. Hypotheses: a near-cancelled line whose
  observed amplitude is a small difference of larger terms (large relative sensitivity), or another shared
  driver. The absolute effect is negligible (~1e-23 strain). The gate's decision is kept (no |c| bound).

## References
- docs/research/2026-12-24-gain-track.md
- docs/research/2026-12-23-residual-lines.md
- docs/research/2026-12-24-o1-census.md
