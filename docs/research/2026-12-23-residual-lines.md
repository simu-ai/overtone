# Residual spectral lines after mains + calibration removal (GW150914 hour)

Date: 2026-12-23. Status: research note. Nothing here is committed or wired into `src/`.

**Data.**
- GWOSC 4 kHz strain, H1 and L1, GPS 1126256896 + 3840 s.
- The run file `data/runs/GW150914_smart_filters.pkl` was copied as a snapshot during the night. Its `mains` and `calibration` templates were subtracted; this gives the "known-removed" data analysed here.
- Noise statistics exclude ±30 s around the merger (GPS 1126259462.4).
- Removal prototypes never touch the protected window (−4…+1 s). Their fits also exclude ±2 s more and 4 s at each end of the hour.

**Scripts and caches.** Everything is in `/private/tmp/claude-501/s/888114121113/scratchpad/lines/`, which is ephemeral. The script names cited below refer to that directory.

**Deliverables.** In `docs/research/residual-lines/`:
- figures `fig1`–`fig6`;
- `residual_lines.csv`: 544 rows. Columns: ifo, f, resolution, ratio, width_fwhm_Hz, hour_width_Hz, whitened_excess_Hz, coherent_frac_K0, amp_mod, dsigma2_36_36, family, class, time_behaviour, known_label, prototype.

## Executive summary

1. **The lines left after the mains and calibration templates are numerous, but together they cost little.**
   - Above 10 Hz there are 252 detected lines in H1 and 292 in L1.
   - Setting *every* detected line bin to the continuum would raise σ(36+36 M☉) by only **+0.69 % (H1) / +0.70 % (L1)** with ideal 1/64 Hz whitening.
   - With a PSD estimated from 4 s segments the gain is **+1.7 % / +1.5 %**, because short-segment PSDs smear lines into neighbouring bins.
   - The effect on BNS range is the same size: +0.75 % / +0.73 %.
2. **Most of the line count is violin modes (~140 per detector) and combs.** Neither matters for a 36+36 template.
   - The σ budget is dominated by a few low-frequency features: the H1 74–79 Hz broad bump (not a line), the H1 40.94/41.01 Hz stochastic pair, the L1 60 ± 0.21 Hz sidebands and the L1 1.9464 Hz comb (fig2).
3. **The deterministic prototypes (A) recover a meaningful share of the upper bound.**
   - Fixed and phase-tracked sinusoids plus the L1 1.9464 Hz comb give σ **+0.10 % (H1) / +0.30 % (L1)**, and **+0.47 % / +0.80 %** for the 4 s-PSD figure.
   - Adding the Lorentzian Kalman smoother for stochastic lines (B), scored honestly by residual power inside the protected window, gives **+0.20 % / +0.36 %** (4 s PSD: +0.96 % / +0.92 %).
4. **The strongest new physics-level finding is a common gain modulation.**
   - Every strong line above ~300 Hz (violins, 331 Hz and 1083 Hz calibration lines) carries the same 0.3–0.4 % rms amplitude modulation on 30–60 s timescales, in phase across lines (fig5).
   - The coupling is ≈ 1 at high frequency and ≈ 0.2–0.35 at 35 Hz. That pattern points to an optical-gain (κ_C-like) fluctuation of the sensing function, not to the lines themselves.
   - Multiplying violin templates by (1 + g(t)), with g taken from the *other* lines, lowers the residual 3–5×.
5. **The current mains model leaves harmonics n ≥ 4 behind, and they follow the tracked grid phase.**
   - They are coherent only when demodulated with n·φ(t) from the existing tracker (fig4): L1 n = 4–14, 16, 18, 20; H1 n = 5, 6, 7, 9, 15, 16, 18.
   - Extending the mains model is the cheapest win.

## 1. Catalogue

**Method** (`s1_spectra.py`, `s1_cat2.py`).
- Median-averaged Welch PSD with Hann segments of 16 s and 64 s (1/16 and 1/64 Hz), with the correct median bias (scipy `_median_bias`).
- Continuum: a 4 Hz running median. Ratio = PSD / continuum.
- **Thresholds** were set by simulation of Gaussian noise through the identical pipeline:

  | Resolution | σ of ratio | Threshold | False peaks per 10–2000 Hz spectrum |
  |---|---|---|---|
  | 1/16 Hz | 0.067 | 1.5 | 0 in 12 sims (1.3 would give 0.9) |
  | 1/64 Hz | 0.136 | 2.0 | 0 in 12 sims (1.8 gives 0.17) |

  The expected number of false peaks is therefore < 0.1 per spectrum.
- Peaks are local maxima over ±2 bins. Line extent is the run above 1 + 3σ.
- Caveat: L1 30–100 Hz is non-Gaussian (mean/median PSD ≈ 1.8), so the Gaussian false-alarm count is optimistic there.

**Counts.**

| | H1 | L1 |
|---|---|---|
| peaks at 1/64 Hz | 242 | 289 |
| extra peaks seen only at 1/16 Hz | 10 | 3 |
| peaks with ratio > 20 (1/64 Hz) | 108 | 95 |
| matched to the O1 line list (±tolerance) | 181 | 251 |
| quad violin modes (incl. harmonics) | 134 | 134 |

The baseline figures of merit with known lines removed are BNS 71.80 Mpc (H1) and 61.04 Mpc (L1).

**Excess power 20–500 Hz.**
- H1: the summed whitened excess is 92 Hz-equivalent, about 19 % of the in-band whitened variance. It is dominated by the 40.94/41.01 Hz pair and the 74–79 Hz bump.
- L1 is dominated by the 499.6 Hz violin fundamental.

**Known-line cross-check** (§4) uses the GWOSC O1 line lists, which have been parsed and expanded into combs.

## 2. Families (each with a null)

| Family | Evidence | Null |
|---|---|---|
| **H1 16 Hz comb**: n·16 Hz, 32–35 detected teeth 64–1800 Hz, rms offset 0.01 mHz, all stable sinusoids | stacked z = 11.1 | jittered-spacing stack. Odd 8 Hz teeth absent (z = 0.8): this is the even half of the O1 "8 Hz OMC-dither" comb |
| **L1 1 Hz comb +0.25 Hz** (D = 0.999974 Hz, offset 0.2507), 19 teeth | z = 10.5; blind scan finds 19 members vs look-elsewhere null max 10 | 10 jitter realisations of the line list. Matches O1 (0.99997 Hz, +18.25) |
| **L1 1.9464 Hz comb** (D = 1.946431), 12 main teeth (+5 sub-teeth) | stacked z = 12.9. Hour-resolution stack: central tooth 95× local median; **sub-teeth at ±26.6 and ±53.2 mHz** (39×, 27×, 6×, 12×) vs control spacing ≈ 2× (fig3) | spacing × 1.0037 control. Instantaneous-frequency correlation between teeth: median r = 0.28 vs 95 % null 0.13 |
| **L1 0.1 Hz grid** (22.7/25.6 Hz OMC-dither combinations, e.g. 73.9 = 22.7 + 2·25.6) | 48/100 narrow non-violin lines within 4 mHz of a 0.1 Hz multiple vs 8 expected, binomial p = 3e-26. With integer-Hz lines removed: 45/97, p = 1e-25 | uniform-offset binomial |
| L1 0.9865 Hz comb, 8–10 teeth | z = 4.2 | jitter stack. Weak |
| H1 1 Hz combs (integer, +0.5 Hz timing LEDs) | integer z = 3.2 (1 member), +0.5 z = 5.4 (3 members) | marginal |
| **Mains harmonics n ≥ 4** following the tracked phase | coherent statistic (Exp(1) under noise) after n·φ(t) demodulation. L1 n = 5 (300 Hz): 29 500 tracked vs 2.1 fixed. H1 n = 5: 297; n = 7: 80; n = 9: 79 | threshold 8.8 = p 0.01 after 66 trials. H1 n = 4, 8, 12 lock at *fixed* phase: they are 16 Hz comb teeth (240/480/720 Hz) |
| **L1 60 ± 0.2103 Hz sidebands** | phase-only bicoherence with the carrier R = 0.525 vs null 99 % 0.15. Control offset ±0.33 Hz: 0.11 | circular-shift null. Genuine modulation of the mains line, e.g. ~4.75 s mechanical/servo period |
| Symmetric sidebands in general | H1 9 pairs vs 7.6 expected (p = 0.37); L1 12 vs 8.4 (p = 0.17) | **not significant** as a population |
| Intermodulation f₁ ± f₂ / 2f₁ − f₂ | H1 19 hits vs 2.9 (p = 0.005); L1 49 vs 1.8 | frequency-shift null. Hits are explained by the comb, mains and 0.1-grid families above. The H1 triads 2·27.417 − 41.013 and 2·27.720 − 41.013 show **no** phase coupling (R = 0.016/0.023 vs null 0.2/0.14) |
| H1/L1 coincidence | 1 line within 2 mHz (35.7066 Hz, O1 "environmental" at both sites) vs 0.2 expected (p = 0.18) | frequency-shift null. **Not significant**; the H1 vs L1 gain tracks are also independent (r = 0.16 vs null 0.28) |

## 3. Time behaviour

**Method.**
- Complex basebands of each line from the full-hour FFT (smooth cos² band mask, ±1/32 Hz; samples every 16 s). The FFT input is a smooth-gated, 10 Hz high-passed hour.
  - The gating and high-pass were essential. A hard ±30 s zero gap leaked sub-10 Hz power ~50× into the 70 Hz region and created spurious "stochastic" lines.
- Per line: coherent fractions of Legendre-K fits (K = 0, 2, 6), envelope modulation, instantaneous frequency, and a concentration statistic for intermittency.
- Classes (`s3_classify.py`):

  | Class | H1 | L1 |
  |---|---|---|
  | stable sinusoid (coh0 ≥ 0.9) | 113 | 153 |
  | stable, slow drift | 8 | 4 |
  | deterministic, modulated | 4 | 3 |
  | partially coherent | 25 | 14 |
  | stochastic/broadened | 18 | 26 |
  | wandering frequency | 13 | 20 |
  | intermittent | 0 | 2 |
  | low-SNR / weak | 71 | 70 |

**Stochastic lines are Lorentzian.**
- Whittle fits to the hour periodogram favour a Lorentzian over a windowed sinusoid by ΔlnL of hundreds (fig6).

  | Lines | FWHM | τ |
  |---|---|---|
  | H1 40.937 (Q 1.3e4) | 3.1 mHz | — |
  | H1 41.013 (Q 5.6e4) | 0.73 mHz | 435 s |
  | H1 27.42/27.50/27.72/28.21/46.09 | 1.4–2.3 mHz | 150–230 s |
  | H1 13.93 roll mode | 2.3 mHz | — |
  | beam-splitter violins (H1 299.5–303.3, L1 306.2, 315.07) | 1.2–4 mHz | — |

- Envelopes are Rayleigh-like.
- The H1 26–47 Hz cluster envelopes are mutually uncorrelated: |r| < 0.31 against a 99 % null of 0.27. Shared drive is therefore not established.

**Correlations.**
- Detrended log-envelopes, with a family-wise threshold from circular-shift nulls, cluster only into the violin/high-frequency group: 23 lines in H1 (mean r ≈ 0.59) and 18 in L1. In H1, 424 pairs have |r| > 0.3 against 19.7 expected.
- This cluster *is* the common gain track:
  - rms 0.32 % (H1) and 0.40 % (L1);
  - split-half reproducibility r = 0.89/0.92;
  - coupling slope ≈ 1.0;
  - timescale 30–60 s.
- Calibration lines in the same data:

  | Line | Correlation with the track | Slope |
  |---|---|---|
  | H1 331.9 Hz | r = 0.46 (0.49 expected for pure gain) | 0.94 |
  | L1 331.3 Hz | r = 0.64 | 0.76 |
  | ~35 Hz lines | — | 0.18/0.35 (H1); negative (L1) |

  This is consistent with an optical-gain fluctuation suppressed below the DARM unity-gain frequency.
- The common mode correlates with 100–300 Hz broadband noise power at r = +0.30 in H1. This suggests the same fluctuation modulates the noise floor slightly. That is tentative.
- Frequency wandering vs the mains dfreq track: only L1 14.438 Hz (r = −0.36) and 19.693 Hz (+0.34) exceed the family-wise threshold of 0.30. This is tentative.
- The L1 300 Hz pair 299.92/300.07 Hz:
  - envelopes are anticorrelated (r = −0.61);
  - amplitudes track mains dfreq (|r| ≈ 0.7);
  - it is a frequency-modulated 5th harmonic that the tracked-phase model absorbs.

**Phase coupling (bicoherence, phase-only).**
- Found only for the L1 60 Hz ± 0.21 Hz sidebands and the mains harmonics.
- None of the tested H1 low-frequency triads show it.

## 4. Cross-check against O1 line lists

O1 matches were checked against a frequency-shift null, using narrow O1 entries only:

| Detector | O1 family | Real matches | Chance (mean) | Significant? |
|---|---|---|---|---|
| H1 | 8 Hz comb | 34 | 0.4 | yes |
| H1 | violin | 55 | 4.6 | yes |
| H1 | calibration | 3 | 0 | yes |
| H1 | environmental | 4 | 0.2 | yes |
| H1 | other combs | 6 | 4.8 | **no** |
| L1 | 22.7/25.6 family | 53 | 1.6 | yes |
| L1 | other combs | 47 | 14.2 | yes |
| L1 | violin | 34 | 5.3 | yes |

**Calibration lines missing from the package model:**
- H1 37.3 Hz, ratio 67;
- L1 33.7 Hz.

Residuals of modelled calibration lines remain at H1 36.7 Hz (ratio 3.5) and 35.9 Hz (2.4). This means the calibration model leaves ~0.1 % of their amplitude; the gain fluctuation alone would explain part of that.

**Unidentified lines** with ratio > 10 that are not in O1:
- H1 27.417, 27.720, 28.214, 40.937, 41.013, 46.089 (all stochastic, Lorentzian) and 452.89 Hz;
- L1 27.896.

These look like O1-era mechanical resonances whose frequency shifted, or that were never listed.

## 5. Removal prototypes

All prototypes are in the scratchpad. Fits run on `prep(x)`: the protected window is zero-filled, ends are tapered and the data are high-passed at 10 Hz. Least squares or smoothing uses only samples outside the protected ±2 s and the 4 s end margins.

| Prototype | Model | Lines | Line excess | σ(36+36) ideal / 4 s PSD |
|---|---|---|---|---|
| **A** | Legendre-K2 sinusoid per stable line; mains n ≥ 4 demodulated with the tracker's n·φ(t) | H1 33 + 7 harmonics, L1 63 + 14 harmonics | median ratio 3.9→1.10 (H1), 4.1→1.07 (L1). Lines > 2: H1 242→210, L1 289→222 | H1 +0.10 % / +0.47 %; L1 +0.21 % / +0.56 % |
| **A2** | L1 1.9464 Hz comb incl. ±26.6/53.2 mHz sub-teeth, fixed sinusoids where the hour periodogram is > 8× local median | 77 teeth/sub-teeth | L1 lines > 2: →215 | L1 total with A +0.30 % / +0.80 % |
| **B** | multi-component complex AR(1) (Lorentzian) Kalman/RTS smoother, W = 2 Hz groups, fitted Γ, q, R; the protected window is *predicted* (in-painted), never observed | H1 16 (27–28, 41, 46, 13.9 Hz, BS violins), L1 10 (60 Hz sidebands, 27–28, 306, 315 Hz) | in-window posterior/prior variance 0.04–0.10 for most lines (10–16 dB), weak lines 0.2–0.3, L1 60.218 only 0.65 (fig6). Injection test on real H1 noise: realised in-window error / line power 0.062 vs model 0.086 (Γ = 3 mHz), 0.014 vs 0.022 (Γ = 0.7 mHz) | A+A2+B: H1 +0.20 % / +0.96 %; L1 +0.36 % / +0.92 % |
| **P3** | violins: Legendre-K6 × (1 + g(t)), with g the SNR-weighted in-phase residual of the *other* strong lines (leave-one-out) | 8 + 8 strongest | residual/noise: H1 995.6 10.5→2.9, 991.7 10.1→2.8, 998.8 9.4→2.8; L1 499.6 84→31, 1012.2 28→5.1, 1014.7 21→4.0 (fig5). A free complex coupling gives d/c₀ = 0.81–1.05, phase < 0.15 rad, i.e. a real multiplicative gain | ~0 (outside 36+36 band) |
| upper bound | all detected line bins → continuum | — | — | H1 +0.69 % / +1.72 %; L1 +0.70 % / +1.55 % |

**Notes on scoring.**
- B lowers the full-hour PSD *below* the noise at the line (0.01–0.13 of the continuum), because the smoother also removes noise in its band. A full-hour PSD figure of merit is therefore not valid for B.
- The B rows instead use P_eff = C + s·(P − C), with s the in-window posterior/prior variance ratio. Treat B's numbers as model-based and checked by injection, not directly measured.
- A's deterministic fits are scored on the full-hour PSD of the residual, which is valid because they are fixed functions.

**What is left after A+A2** (σ² deficit, % of σ²):
- H1: 1.26 of 1.45 remain. Of that, 0.31 is the 74–79 Hz bump, 0.28 the 40.94 Hz line, and 0.42 lies in features B addresses.
- L1: 0.91 of 1.40 remain. The 60 ± 0.21 Hz sidebands are 0.14, the 87.1 Hz broad feature 0.05, and the 1.9464 Hz comb teeth 0.03–0.04 each (only partly removed: they wander).

## 6. Ranked recommendations for the next models

1. **Extend the mains model to harmonics n = 4…20, using the existing tracked phase n·φ(t)**, with per-harmonic Legendre-K2 complex amplitude.
   - Evidence: fig4 shows coherent statistics up to 3e4 tracked vs ~2 fixed.
   - The L1 300 Hz "pair" is this harmonic, frequency-modulated.
   - Cost: very low (reuses the tracker). Gain: part of prototype A (its σ share was not separated); mainly cleaner 240–1200 Hz.
   - Skip n = 4, 8, 12 in H1: those are 16 Hz comb teeth.
2. **Add a shared multiplicative gain track g(t) for all lines above ~100 Hz** (violins, calibration 331/1083 Hz, mains harmonics).
   - Evidence: a common 0.3–0.4 % rms modulation, split-half r ≈ 0.9, coupling ≈ 1 at high frequency, and residuals 3–5× lower out of sample.
   - The track can be estimated jointly from the strong lines (it is effectively κ_C). The protected window then needs g interpolated: its 30–60 s correlation time makes a 5 s gap benign.
   - Matters for whitening/glitch statistics at 500–2000 Hz more than for σ.
3. **Complete the calibration model.**
   - Add H1 37.3 Hz (ratio 67) and L1 33.7 Hz.
   - Let the amplitudes carry slow drift or the shared gain at 331 Hz and above.
   - The residuals at H1 35.9/36.7 Hz (ratios 2.4–3.5) indicate the current fit leaves slow amplitude variation behind.
4. **Comb models with a shared fundamental**, fitted as one component each:
   - H1 n·16 Hz;
   - L1 0.999974 Hz + 0.2507;
   - L1 1.946431 Hz with ±26.6/±53.2 mHz sub-teeth;
   - L1 22.7/25.6 Hz integer combinations.

   These are all stable sinusoids, so fixed LS works (prototype A/A2 shows it). The modelling value is fewer free frequencies and principled extension to sub-threshold teeth. The 1.9464 Hz comb teeth wander, so give each tooth a slow phase track (Legendre K2–K6) or treat it as a periodic transient in the time domain (not tried).
5. **A Lorentzian line component (complex AR(1) Kalman/RTS, in-painting the protected window)** for the stochastic lines:
   - H1 40.94/41.01, 27.4–28.2 and 46.09 Hz;
   - BS violins;
   - L1 27–28 Hz;
   - L1 60 ± 0.21 Hz sidebands, better modelled as carrier × narrow-band modulation, since they are phase-coupled to the carrier.

   This roughly doubles the in-window gain of A. Validation by injection matched the predicted error. It must be scored by in-window prediction error, never by full-hour PSD.
6. **Not a line model:** the H1 74–79 Hz bump (0.4 % of σ² in three features) and L1 87.1 Hz are broad features. They belong in the PSD/continuum estimate, or need a short-time PSD treatment; subtraction will not help.

**Overall expectation.** Doing 1–5 well is worth at most ~0.5 % σ with ideal whitening and ~1–1.5 % with 4 s PSDs. The lines are worth cleaning for robustness and for downstream statistics more than for range.

## Limitations

- **One hour of one event.** Families, classes and correlation thresholds are not validated on other data.
- **The classifier is confused by neighbours inside the analysis band.** The 1.9464 Hz comb teeth are labelled "wandering" because their unresolved ±26.6 mHz sub-teeth sit inside the 1/16 Hz band. Crowded lines are flagged in the CSV.
- **The L1 30–100 Hz continuum is non-Gaussian** (mean/median ≈ 1.8), so the false-alarm estimates there are optimistic.
- **The B figure of merit is model-based** (posterior variance), supported by a 4-realisation injection test only.
- **The run file was snapshotted while another agent was editing the package.** Templates from a later run could differ slightly, especially at mains/calibration residual frequencies.
- **Some correlations are only marginally above their family-wise null** and should be treated as hypotheses: frequency wandering vs mains (r ≈ 0.35) and gain vs broadband noise (r = 0.30).

## Figures

- `residual-lines/fig1_catalogue.png`: ratio spectra with threshold and family labels.
- `residual-lines/fig2_sigma_budget.png`: σ² deficit per feature, and prototype gains vs upper bound.
- `residual-lines/fig3_combs.png`: H1 16 Hz fold, L1 1 Hz fold, and the L1 1.9464 Hz stacked comb with sub-teeth.
- `residual-lines/fig4_mains_harmonics.png`: mains harmonics, coherent statistic with fixed vs tracked phase.
- `residual-lines/fig5_gain_track.png`: the common gain track, violin residual reduction, and coupling vs frequency.
- `residual-lines/fig6_stochastic_lines.png`: Lorentzian vs stable line, and B in-window suppression.
