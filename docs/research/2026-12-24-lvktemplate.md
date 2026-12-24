# Quick look: the LVK collaboration's own waveform as the signal model (lvktemplate), 2026-12-24

**Question.** We subtract LVK's published best-fit waveform instead of our grid-fitted template (IMRPhenomD,
equal aligned spins, free amplitude and phase per detector). What is left at the merger? How does it compare with
our residual? How much does it vary across the LVK posterior?

**Inputs.** GWTC-2.1 PE data release (Zenodo record 6513631), files
`IGWN-GWTC2p1-v2-<EVENT>_PEDataRelease_mixed_cosmo.h5` (87–226 MB each), analysis label **`C01:IMRPhenomXPHM`**
(bilby 1.0.4, lalsimulation 2.4.0). The release uses f_low 20 Hz and f_ref 20 Hz, except GW190521, which uses
f_ref 10 Hz. Calibration is a 10-node cubic spline. Distance and time were marginalised and then reconstructed.
Data: our generic-spin runs, cleaned strain = `seg.data − dec.known_noise`, H1 and L1 only.
Code: `docs/research/lvktemplate/code/` (`lvk.py` generates the waveform; `compare.py`, `posterior.py`,
`validate_linear.py`, `check_snr.py`, `calib_effect.py`; two figure scripts).

**Waveform conventions (checked).** We reproduce bilby's pipeline step by step:
- The spins come from `SimInspiralTransformPrecessingNewInitialConditions` at the release's f_ref. The waveform is
  `ChooseFDWaveform` XPHM with the settings of that era (PrecVersion 223, HM release 122019, FinalSpinMod 3).
- The detector projection is F₊h₊ + F×h× with a shift of exp(−2πif(t_geo + delay − t₀)), plus the sample's
  calibration spline.
- The waveform starts at 15 Hz with a 15–18 Hz taper and is tapered to the protected window. Less than 0.1 % of
  its energy falls outside that window.

Checks:
- **ι matches** the stored value. The **optimal SNR with the release PSD matches** the stored H1/L1_optimal_snr
  up to exactly bilby's Tukey window factor (1/√0.875 for 4 s, 1/√0.9375 for 8 s, 1/√0.969 for 16 s).
- Today's default XPHM settings would be 3 % off for GW190521; the legacy settings match within 0.1 %.
- **On our data the LVK waveform peaks at zero lag**: |Δt| ≤ 0.7 ms, phase ≤ 0.11 rad. We do not maximise it over
  anything.
- The calibration spline of the max-L sample changes h by only 0.6–8 % (≤ 1.1 SNR units).
- The "max-L" sample maximises the distance- and time-marginalised likelihood. Its distance is therefore a
  conditional draw: one common amplitude refit gives A = 1.04–1.09, and this changes the removed power by ≤ 2.

## Results (max-L sample; leftover = `overtone.pipeline.leftover`, our 76-template bank about our fit, ±256 s, residual PSD)

| event | published net SNR (median) | LVK on our data H1 / L1 / net (no maximisation) | ours H1 / L1 / net | match H1 / L1 | signal power removed, ours → LVK (ρ²) | leftover \|z\| H1 (p), ours → LVK | L1 (p) | network ρ² (p) |
|---|---|---|---|---|---|---|---|---|
| GW150914 | 26.0 | 20.52 / 13.93 / 24.80 | 20.41 / 13.94 / 24.72 | 0.994 / 0.992 | 605.6 → 608.1 | 3.07 (0.49) → 2.97 (0.57) | 2.38 (0.92) → 2.44 (0.89) | 9.8 (0.93) → 10.3 (0.90) |
| GW151226 | 12.7 | 10.80 / 8.69 / 13.86 | 10.68 / 8.05 / 13.37 | 0.970 / 0.959 | 174.2 → 189.3 | 2.76 (0.98) → 2.71 (0.98) | 3.75 (0.34) → 3.63 (0.44) | 19.5 (0.50) → 18.9 (0.57) |
| GW170104 | 13.8 | 9.58 / 10.49 / 14.20 | 9.59 / 10.18 / 13.98 | 0.983 / 0.979 | 193.2 → 199.2 | 2.82 (0.74) → 2.88 (0.70) | 2.83 (0.77) → 2.54 (0.92) | 13.4 (0.73) → 11.3 (0.89) |
| GW170814 | 17.7 | 9.74 / 14.24 / 17.25 | 9.47 / 14.11 / 17.00 | 0.990 / 0.991 | 289.0 → 294.8 | 3.96 (0.05) → 3.61 (0.14) | 2.86 (0.72) → 2.67 (0.84) | 19.2 (0.18) → 16.6 (0.35) |
| GW190521 | 14.3 | 8.76 / 12.88 / 15.57 | 8.72 / 11.91 / 14.76 | 0.934 / 0.918 | 217.4 → 239.1 | 1.81 (0.82) → 1.63 (0.90) | **3.76 (0.019) → 2.52 (0.36)** | 15.2 (0.08) → 8.5 (0.53) |

"Removed" is the sum over detectors of 2Re⟨d,h⟩ − ⟨h,h⟩: how much the residual's energy goes down, in ρ² units on
our PSD. "match" is the time- and phase-maximised overlap of the two templates. The difference waveform
(ours − LVK) has SNR 2.3 / 2.3, 3.3 / 2.5, 1.8 / 3.0, 1.8 / 2.5 and 3.2 / 5.1 (H1 / L1) for the five events.

**Posterior spread** (100 random draws, each subtracted instead of the max-L; same statistic and null). The null
lies outside the protected window, so it is the max-L one. The on-source z follows by linearity (z_max-L plus the
matched filter of h_max-L − h_k). A full `leftover()` run on one draw checks the shortcut: GW190521 gives ρ² 23.85 against the shortcut's 23.91
(p 0.004 for both), and GW151226 gives 19.90 against 19.97 (p 0.46 for both).

| event | ρ² median [10–90 %] (null median / q99) | network p median [10–90 %] | H1 p median (share < 0.05) | L1 p median (share < 0.05) |
|---|---|---|---|---|
| GW150914 | 10.8 [7.7, 16.6] (14.6 / 27.5) | 0.86 [0.33, 0.99] | 0.47 (0.01) | 0.88 (0.00) |
| GW151226 | 19.8 [19.0, 20.4] (19.5 / 32.3) | 0.48 [0.42, 0.55] | 0.94 (0.00) | 0.33 (0.00) |
| GW170104 | 13.3 [10.9, 17.4] (15.7 / 28.9) | 0.74 [0.35, 0.92] | 0.68 (0.00) | 0.78 (0.00) |
| GW170814 | 18.8 [15.8, 20.1] (15.0 / 28.3) | 0.20 [0.14, 0.42] | 0.06 (0.33) | 0.51 (0.03) |
| GW190521 | 14.8 [8.4, 21.5] (8.8 / 21.2) | 0.09 [0.009, 0.55] | 0.54 (0.03) | **0.04 (0.63)** |

Figures: `lvktemplate/traces.png` shows the whitened residuals at the merger, with ours, LVK's and the difference
in separate lanes. `lvktemplate/posterior_leftover.png` shows the leftover p for every posterior draw against ours
and the max-L.

## What it shows

- **The conventions are right and the LVK waveform fits our cleaned data at least as well as our own fit.** It
  does so with no per-detector amplitude, phase or time freedom. It removes more signal power in every event:
  +2.5, +15.1, +6.0, +5.8 and +21.7 ρ². With ~15 parameters against our 3–4, part of the gain for a fixed noise
  realisation is fitted noise (a few ρ² units).
- The gains for **GW151226 (+15)** and **GW190521 (+22)** are larger than that, and the matches are low there
  (0.96–0.97 and 0.92–0.93). Our template misses real physics in these two events: the mass ratio and precession
  for GW151226 (max-L 21.4 + 6.2, χ_p 0.83, against our 13.9 + 9.0). For GW190521 our fit is stuck at q = 1
  (max-L 187 + 156 detector-frame, χ_eff 0.41, χ_p 0.77).
- **GW190521 L1: the leftover with our template comes from our template.** With the LVK max-L it falls from
  |z| 3.76 (p 0.019) to 2.52 (p 0.36). The L1 20–60 Hz energy in the merger window falls from 1.82× to 0.54× the
  off-source median. The difference waveform has SNR 5.1 in L1.
- **But for GW190521 the signal uncertainty is as large as the effect.** Across the LVK posterior the L1 leftover p
  has a median of 0.04, and 63 % of the draws give p < 0.05. The max-L is the best case, not the typical one.
- **GW170814 H1's marginal leftover** (|z| 3.96, p 0.05) moves only to 3.61 (p 0.14) with the LVK max-L. A third of
  the draws give p < 0.05. Something in H1 near the merger stays whatever the template, at a modest significance.
- **GW151226**: the posterior draws barely move the statistic (ρ² 19.0–20.4). The template differences sit in the
  long inspiral, not in the ±5 ms merger window, so the leftover check cannot see them. They show only as removed
  power (+15).
- **GW150914 and GW170104 show no change**: the leftover p is 0.7–0.9 with either template, and so is the bulk of
  the posterior draws.
- **Refit on top of the LVK waveform** (free complex amplitude per detector at the LVK time):
  - Phase: δφ is −0.09 to +0.12 rad everywhere.
  - Amplitude: δA is H1 +0.00 to +0.06 and L1 +0.06 to +0.17. Most of this is the common distance draw
    (A = 1.04–1.09).
  - What remains is an L1-minus-H1 excess of +0.09 on average over the five events, about 2σ. That is a hint of a
    relative scale (our PSD against LVK's, or the calibration) and not a finding.
  - The best lag within ±5 ms often lands on the edge of that window: it is noise.

## Verdict

**Impactful for the signal model and for the cross-event test.**
- Our template is good enough for GW150914, GW170104 and GW170814: it matches LVK to ≥ 0.98, and the leftover is
  the same with either template.
- It is measurably incomplete for GW151226 and GW190521. For GW190521 the "L1 leftover" is a template artefact.
- The residual at the merger also depends at the O(1) level in p on which posterior draw is subtracted. Any
  merger-stacking claim must marginalise over the LVK posterior; one point estimate is not enough.

## Recommendation / next step

1. Add a **"fixed external signal" component** that takes the strain of a given PE sample (this code: XPHM with the
   legacy settings, calibration spline, one common amplitude refit) and does not fit it. Make it the default for
   catalogued events. Keep our search as the fallback and as a cross-check (report the match and the removed-power
   gap in the event summary).
2. For the cross-event and stacking test, use **N ≈ 100 posterior draws** with the linearity shortcut (~4–11 s per
   draw per event) and report the distribution of the statistic, not one value.
3. GW170814 H1 (persistent |z| ≈ 3.6–3.9) is the one leftover that survives the template change. It is worth a
   time-frequency look and a check against the H1 glitch and line lists.
