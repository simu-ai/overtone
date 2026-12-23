# Mains harmonics 4–20 and the L1 60 ± 0.21 Hz sidebands (follow-up #1 to the residual-lines study)

Date: 2026-12-24. Status: research note. Nothing here is committed, and nothing in `src/` has changed. The
proposed code is a patch in the scratch folder (see "Recommendation").

**Data.**
- GW150914 hour: GWOSC 4 kHz, H1 and L1, GPS 1126256896 + 3840 s.
- The finished run `data/runs/GW150914_smart_filters.pkl` (mains v1.1, calibration, signal).
- The mains component sees "raw − calibration − signal", prepared exactly as `MainsComponent._prepare` does it: protected samples zeroed, 0.5 s fades.
- Noise statistics (Welch spectra) leave out ±30 s around the merger.

**Scripts.** All in `/private/tmp/claude-501/s/888114121113/scratchpad/mains-harmonics/` (ephemeral):

| Script | What it does |
|---|---|
| `mh.py` | helpers |
| `s1`–`s3` | significance tests |
| `s2_cv.py`, `s2b_cv8.py` | knot spacing by cross-validation |
| `s5`, `s6` | templates and scoring |
| `q2_*` | tracker extension |
| `q3_absorb.py` | comb-tooth leakage |
| `q4_*` | sidebands |
| `p_run.py`, `p_score.py`, `p_time.py` | the patched component on the real hour |
| `figs.py` | the figures |

## Summary

1. **The template-only extension works and is cheap.** Harmonics n ≥ 4 are fitted by least squares on the tracked phase n·φ(t). Each harmonic gets its own coupling basis, picked by cross-validation, plus a fixed 60n Hz nuisance term.
   - **Real harmonics.** Each is tested against a null of 60 lagged phases plus 6 offset bands, with p < 2.5·10⁻⁴ (Bonferroni over 40 tests):
     - H1: n = 4, 5, 6, 7, 8, 9, 15, 16, 18;
     - L1: n = 4–16, 18, 20.
   - **Line removal** (line excess, 16 s Welch, ±0.15 Hz over the floor 1–3 Hz away):

     | Line | Before | After |
     |---|---|---|
     | L1 300 Hz | 34.7 | 1.14 |
     | L1 420 Hz | 3.19 | 1.01 |
     | L1 240, 360, 540 Hz | 1.45–1.64 | 1.03–1.04 |
     | H1 300 Hz | 3.40 | 1.07 |
     | H1 420 Hz | 1.13 | 1.05 |

   - **σ(36+36) gain is negligible:** +0.0007 % (H1) and +0.009 % (L1); +0.0005 % / +0.012 % with a 4 s PSD.
   - **Cost:** about +2 s per detector per fit and +4–7 s per template evaluation on the hour.
   - **Signal safety:** a hard-edged burst inside the protected window leaves the template identical to the bit.
2. **Adding high harmonics to the EKF buys nothing.**
   - Their phase information Σn²·SNR is small: +8 % for L1 (n = 5 dominates), < 1 % for H1.
   - Effect on the phase: posterior σφ 0.0057 → 0.0055 rad (L1), unchanged in H1. The phase moves by 0.002 rad rms (L1) and 0.001 rad (H1), well below the posterior σφ.
   - Held-out residuals are unchanged in the 3rd decimal.
   - **The GW170814 witness test is not possible.** The public 2017 strain has the mains lines already removed, and the only DARM channel in the auxiliary release is sampled at 512 Hz, where n = 4 sits at peak/median 1–4.
   - **Recommendation:** keep the EKF on harmonics (1, 2, 3).
3. **Comb collisions are not a problem if two things are done:**
   - (a) the weak harmonics use low-order bases;
   - (b) a fixed sinusoid at exactly 60n Hz is fitted jointly and left out of the template.

   Evidence:
   - The tracked phase wanders so much that |⟨e^{inφ}⟩| = 0.007–0.02.
   - The absorbed fraction of a fixed tooth is 7·10⁻⁵ (constant coupling) to 6·10⁻⁴ (Legendre-2).
   - With the default 64 s knots it would be **6 %**. For H1 n = 4 that is as large as the genuine mains part.
4. **The L1 60 ± 0.21 Hz sidebands are a *stochastic* amplitude modulation, not a deterministic one.**
   - Spectral peak 0.204–0.226 Hz (std 8 mHz between 8 min blocks), Q ≈ 3–4, 8 % rms, mostly in-phase (AM).
   - They are specific to 60 Hz: < 0.7 % on 180 Hz, none on 120 or 300 Hz.
   - A carrier-locked fixed-frequency sideband model has *negative* cross-validated gain for every basis tried.
   - A damped-oscillator (SHO) Kalman smoother predicts only **32 %** of the sideband excess inside artificial 7 s gaps. In the real protected window its posterior/prior variance ratio is 0.71.
   - The in-window gain is at most ~0.03 % in σ. **Not worth adding to the mains model now.**

## Q1. Template-only extension n = 4…20

**Method.**
- **Measurements.** Bands n·60 ± 1 Hz, sampled at 2 Hz on the tracker's grid (the tracker's `harmonic_bands`). Each is demodulated with e^{−inφ(t)} from the run's tracker.
- **Excluded samples.** The same as the tracker's: samples whose 0.5 s window touches the protected or faded samples, and the tapered ends.
- **Noise variance.** Median of |z|²/ln 2 over six bands 2.5–4.5 Hz away. Using the median makes it robust to a line in one of those bands. The tracker's mean over two bands was badly biased at L1 1020 Hz.

**Significance (fig1).**
- **Statistic:** Δχ² of a constant (2 dof) and a Legendre-2 (6 dof) coupling, in units of the measured noise.
- **Null:** the same fit with the tracked phase circularly shifted by 60 lags (60–3780 s), plus the 6 offset bands.
- **Calibration of the null:** the null median is 1.1–2.1, against 1.39 expected for χ²₂, so it is well calibrated.

| n | f [Hz] | H1 Δχ²₀ tracked / fixed | H1 kept | L1 Δχ²₀ tracked / fixed | L1 kept |
|---|---|---|---|---|---|
| 4 | 240 | 39 / **577** | yes (tooth in nuisance) | 1314 / 3 | yes |
| 5 | 300 | 3699 / 5 | yes | 84 118 / 9 | yes |
| 6 | 360 | 25 / 0.4 | yes | 1305 / 3 | yes |
| 7 | 420 | 154 / 3 | yes | 5662 / 2 | yes |
| 8 | 480 | 50 / **96** | yes (tooth in nuisance) | 321 / 5 | yes |
| 9 | 540 | 154 / 2 | yes | 1373 / 26 | yes |
| 10 | 600 | 15 / 4 (p 6e-4) | no | 124 / 1 | yes |
| 11 | 660 | 15 / 1.5 (p 7e-4) | no | 20 / 1 | yes |
| 12 | 720 | 9 / **36** | no (tooth only) | 28 / 2 | yes |
| 13 | 780 | 3 / 2 | no | 28 / 3 | yes |
| 14 | 840 | 3.5 / 0.5 | no | 51 / 3 | yes |
| 15 | 900 | 24 / 0 | yes | 8 (L2: 30, p 4e-5) / 2 | yes |
| 16 | 960 | 70 / **35** | yes (tooth in nuisance) | 25 / 1 | yes |
| 17 | 1020 | 0.1 / 4 | no | contaminated: violin 2nd-harmonic forest 1014–1025 Hz | no |
| 18 | 1080 | 18 (L2: 42) / 4 | yes | 23 / **45** | yes (fixed line in nuisance) |
| 19 | 1140 | 3 / 1 | no | 3 / 6 | no |
| 20 | 1200 | 4 (L2: 25, p 3e-4) / 2 | marginal, not kept | 19 / 1 | yes |

- The list reproduces the residual-lines study.
- **Additions:**
  - H1 n = 4 and 8 have a genuine tracked-phase part *on top of* the 16 Hz comb tooth;
  - H1 n = 6;
  - L1 n = 15.
- **Fixed lines exactly at 60n Hz that are not the mains:**
  - H1 240, 480, 720 and 960 Hz: 16 Hz comb;
  - L1 540 and 1080 Hz (origin not identified).

**Knot spacing (fig3, left).**
- Blocked 5-fold cross-validation with 16 s blocks. Candidates: constant, Legendre-2, and cubic splines with knots every 1920, 960, 512, 256, 128, 64, 32 and 16 s. The score is the held-out power removed, in noise units.
- The best spacing follows the line's SNR per 0.5 s sample:

  | Lines | SNR per sample | Best basis |
  |---|---|---|
  | L1 60, 180, 300 Hz | 5.8–188 | 64 s |
  | H1 60 Hz | 489 | 128 s |
  | H1 120/180 Hz, H1 300 Hz, L1 120/420 Hz | 0.26–10 | 256 s (H1 300 Hz: 256–512 s) |
  | L1 240/540 Hz, H1 420/540/960 Hz | 0.008–0.1 | 960–1920 s |
  | the rest | ~0.002–0.01 | Legendre-2 or constant |

- **64 s knots on a weak harmonic overfit badly.**
  - CV loss is −200 to −1800 noise units for H1 n = 9–14, while the null with the same basis gives ≈ 0.
  - Such a coupling would subtract noise-shaped junk, including across the protected window.
  - So one fixed spacing for all harmonics is wrong. The patch picks the basis per harmonic by CV, which costs ~1 s.

**Results on the hour (patched component, fig2).**
- The table below uses line excess (16 s Welch). "Band ratio" is the power in ±1 Hz over the floor 1.5–4 Hz away, and is used where the line is FM-broadened.

  | Line | v1.1 | v1.2 | Basis | SNR/sample |
  |---|---|---|---|---|
  | L1 240 | 1.64 | 1.03 | 1920 s | 0.089 |
  | L1 300 | 34.66 (band 7.09) | 1.14 (band 1.16) | 64 s | 5.8 |
  | L1 360 | 1.55 | 1.03 | Leg-2 | 0.089 |
  | L1 420 | 3.19 | 1.01 | 256 s | 0.40 |
  | L1 480 | 1.08 | 0.97 | Leg-2 | 0.023 |
  | L1 540 | 1.45 | 1.04 | 960 s | 0.10 |
  | L1 600–1200 | 0.97–1.05 | 0.96–1.01 | Leg-2/const/1920 | 0.002–0.009 |
  | H1 240 | 1.35 | 1.32 (1.06 if the nuisance tooth is also subtracted) | Leg-2 | 0.005 |
  | H1 300 | 3.40 (band 6.14) | 1.07 (band 5.76) | 512 s | 0.26 |
  | H1 420 | 1.13 | 1.05 | 1920 s | 0.013 |
  | H1 480 / 540 / 960 | 1.07 / 1.05 / 1.05 | 1.05 / 0.99 / 1.04 | const / 960 / 256 | 0.003–0.013 |

  The H1 300 Hz band ratio stays at 5.8 because the beam-splitter violin modes (299.5–303.3 Hz) are in the band. They are not mains.
- **σ(36+36) and BNS range** (64 s Welch, the same pipeline as the residual-lines study):

  | Detector | σ | σ, 4 s PSD | BNS range |
  |---|---|---|---|
  | H1 | +0.0007 % | +0.0005 % | 71.166 → 71.169 Mpc |
  | L1 | +0.0094 % | +0.0121 % | 60.566 → 60.578 Mpc |

  The value is cleaner 240–1200 Hz data (whitening, glitch statistics), not range.
- **One unexplained residual: L1 300 Hz keeps ~3 % of its power.** The held-out excess is +0.17 noise units per sample against an SNR of 5.7 per sample.
  - Phase error would explain only (5·σφ)² ≈ 0.1 %.
  - Faster knots do not help (CV at 8 s and 16 s blocks).
  - Not resolved.

## Q2. Tracker extension: high harmonics in the EKF measurement

**Setup.**
- The tracker re-run on the hour (band 50–1220 Hz) with harmonic sets (1, 2, 3); (1, 2, 3, 5); L1 (1–7, 9); H1 (1, 2, 3, 5, 7, 9); and single-harmonic sets.
- Every run uses the model's prior and 64 s couplings. Each run takes 2.5–3.3 s.

**Results.**

| Detector | Harmonic set | Median σφ | NIS/2H | Σn²·SNR |
|---|---|---|---|---|
| L1 | (1, 2, 3) | 0.0057 | 1.26 | 1758 |
| L1 | (1, 2, 3, 5) | 0.0055 | 1.23 | 1902 |
| L1 | 1–7, 9 | 0.0055 | 1.11 | 1937 |
| H1 | (1, 2, 3) | 0.0103 | — | 515 |
| H1 | (1, 2, 3, 5, 7, 9) | 0.0103 | — | 520 |

- **The phase barely moves.** Between L1 (1, 2, 3) and (1–7, 9) it changes by 0.0018 rad rms (after removing the 64 s spline the couplings absorb). For H1 the change is 0.0010 rad. Both are far inside the posteriors (fig5).
- **Held-out prediction does not improve.** n = 5 predicted from (1, 2, 3) versus (1, 2, 3, 4, 6, 7, 9) leaves +0.1713 versus +0.1703 noise units per sample. H1 n = 3, 5, 7 and 9 are identical to 4 digits.
- **The extended set does not hurt either.** NIS per harmonic falls because the extra harmonics are near noise.

**Side finding: in L1 the 60 Hz line is not on the common grid phase at the 0.05 rad level.**
- The phase from 60 Hz alone differs from the 180 Hz phase by 0.051 rad rms, against 0.021 rad expected from the two posteriors.
- The 300 Hz phase agrees with the 180 Hz phase: 0.020 against 0.016 rad.
- That fits the 60 Hz-specific modulation of Q4.
- Dropping n = 1 from the L1 tracker changes nothing: held-out n = 4–9 are identical to 4 digits, because n = 3 carries 95 % of the phase information.

**The witness test (GW170814) cannot be done for n ≥ 4.**
- **Strain.** The GWOSC 4 kHz strain (`*_GWOSC_4KHZ_R1-1186739814-4096`, downloaded to scratch) has the mains lines removed:

  | Detector | 60 Hz peak/median (64 s PSD) | n = 2–20 |
  |---|---|---|
  | H1 | 2.9 | ≤ 2.2 |
  | L1 | 21.6 | ≤ 2.2 |

- **DARM channel.** The auxiliary release's `LSC-DARM_OUT_DQ` is sampled at 512 Hz, so n ≤ 4. In 10 files per site, n = 4 sits at peak/median 1–4, while the magnetometers show it at 10³–10⁴.
- An "agreement with witness" for high harmonics would need DARM at ≥ 2 kHz with lines present. That is not in the public O1/O2 releases as far as checked.

**Conclusion:** keep the EKF on harmonics (1, 2, 3).

## Q3. H1 comb collisions (240, 480, 720, 960, 1200 Hz = 16 Hz × 15, 30, 45, 60, 75)

**Why the collisions are separable.**
- Over the hour the grid phase wanders by many radians, so a tracked harmonic and a fixed sinusoid at the same nominal frequency are nearly orthogonal: |⟨e^{inφ}⟩| = 0.007–0.02 for n ≥ 4.
- How much of a fixed tooth the tracked basis can absorb depends on the basis (fig3, right):

  | Basis | Fraction of the tooth absorbed |
  |---|---|
  | constant | 4·10⁻⁵–5·10⁻⁴ |
  | Legendre-2 | 2·10⁻⁴–1·10⁻³ |
  | 512 s knots | 0.1–1 % |
  | 64 s knots | **2–6 %** |

- **What 64 s knots would do at H1 240 Hz.** The tooth has Δχ² = 577, so 6 % leakage is ≈ 35. That is as large as the genuine tracked part (Δχ² = 39).

**Remedy, as implemented in the patch.**
- (a) Per-harmonic low-dof bases chosen by CV.
- (b) The joint model z_n = a_n(t)e^{inφ} + d·1 in the demodulated frame. The fixed term d is fitted but *not* part of the mains template. Its amplitude is stored as a diagnostic (`fixed_amp`).

**Effect of the joint term.**
- It changes the fitted mains couplings by 7 % at H1 n = 4 and ≤ 2.7 % elsewhere.
- The tooth is fully left for a future comb model: H1 240 Hz stays at 1.32 and would go to 1.06 if the tooth were also removed.
- The unit test injects a 240 Hz tooth on top of tracked harmonics. The tooth survives at full strength, and the fitted nuisance amplitude matches the injected one.
- **Backfitting with a future comb component** will converge quickly because the overlap is ~1 %.

## Q4. L1 60 ± 0.21 Hz sidebands

**Analysis.**
- The 60 Hz baseband is demodulated with the tracked phase.
- The coupling a(t) (64 s knots) is fitted, giving the modulation m(t) = (y − a)/a.
- m(t) is split into in-phase (AM) and quadrature (PM) parts (fig4).

**Findings.**
- **Mostly AM.**
  - 0.17–0.25 Hz excess: 7.7× the floor in-phase, 2.8× in quadrature.
  - rms depth: 5.9 % in-phase, 3.0 % in quadrature.
  - Mirror-symmetric sidebands are what real AM produces, which is consistent with the carrier-locked bicoherence (R = 0.53) of the previous study.
- **Not stable.** The peak frequency per 480 s block is 0.219, 0.206, 0.220, 0.219, 0.204, 0.226, 0.220, 0.207 Hz.
  - Errors are ±0.001–0.003 Hz, so the scatter of 8 mHz std is real.
  - HWHM is 18–34 mHz.
  - The ML damped-oscillator fit to the AM part gives f₀ = 0.217 Hz, FWHM 71 mHz (Q ≈ 3), rms 8 %. ΔlnL = 1011 against white noise.
- **Specific to the 60 Hz coupling.** In-phase excess is 1.17 at 180 Hz (depth < 0.7 %), 1.01 at 120 Hz and 1.10 at 300 Hz.
  - So this is not grid-frequency modulation, which would scale with n.
  - It is a modulation of the 60 Hz coupling path.
- **H1** shows a weak PM at 0.221 Hz (FWHM 52 mHz, 0.9 % rms, ΔlnL = 29).
- **Hypothesis (not tested, no auxiliary data for 2015):** a 0.2 Hz, Q ≈ 3 process at both sites looks like secondary-microseism motion modulating a 60 Hz magnetic or electric coupling.
- **The noise around the line is not flat.** The L1 continuum rises from ~2.1·10⁻⁴⁶ at 61.5–63.5 Hz to ~5·10⁻⁴⁶ at 57.5–60.5 Hz.
  - Part of the "4.1" line excess is this hump: against a local floor (59.35–59.65 / 60.35–60.65 Hz) it is 2.98.
  - The quadrature "modulation" fitted with a free noise level is broadband (Q 0.2). It is mostly this hump, not a modulation.

**Models tried.**

| Model | Result |
|---|---|
| Deterministic sidebands, carrier-locked, Ω = 0.2103 or 0.2173 Hz, amplitudes constant or on 512/128/64/16 s splines | blocked-CV gain −14 to −2.8·10⁵ noise units, i.e. worse than no model for every basis |
| SHO Kalman/RTS smoother on the AM part (4 parameters incl. noise level) | in 40 artificial 7 s gaps (the protected footprint) it predicts **32 %** of the in-gap excess (in-gap energy / noise: 1.83 → 1.57); in the real window posterior/prior = 0.71 |
| the same smoother on the AM part, in-sample (outside any gap) | 60 Hz line excess 4.10 → 2.52, sidebands / local floor 4.88 → 1.54, σ +0.085 %; it also removes noise, so this is an upper bound, not a gain |
| the same, AM + PM | 0.53 and σ +0.31 %; this is a Wiener-filter removal of the noise hump and **not legitimate** |

**Expected honest gain.** About 30 % of the sideband contribution, i.e. ≲ 0.03 % in σ.

**Recommendation.**
- Do not put the sidebands into the mains model.
- If wanted later, add a separate "stochastic line modulation" component: an SHO prior on a_1(t), scored by in-window prediction like prototype B of the residual-lines study.
- **The real limit to L1 60 Hz is the line's own broadband AM/PM and the continuum hump, not missing sidebands.**

## Q5. Runtime (full hour, one detector, this machine, while another job was running)

| Step | v1.1 | v1.2 |
|---|---|---|
| `fit` | ≈ 4 s | 5.3 s (H1) / 6.3 s (L1); the extra harmonics take 1.2 / 2.0 s, mostly the CV over 8 bases × 5 folds |
| `template` | 2.6 / 3.0 s | 6.8 / 10.1 s (9 / 15 extra harmonics; cubic-spline evaluation at the full rate dominates) |

- A full refine pass grows by ~15–20 s over both detectors. The run's passes take 29–75 s, so that is a 20–50 % increase.
- **Possible speed-up:** evaluate a(t) on the 2 Hz grid and interpolate. Not done.

## Recommendation for the mains model

Adopt **mains v1.2**, a patch in `/private/tmp/claude-501/s/888114121113/scratchpad/mains-harmonics/mains-v1.2.patch`. It applies cleanly with `git apply`, and all 72 tests pass on a patched copy, including 3 new ones.

**What the patch changes.**
- **New settings:**
  - `extra_harmonics = range(4, 21)`;
  - `extra_alpha = 0.01` (Bonferroni over the harmonics);
  - `cv_block = 16 s`.
  - `harmonics = (1, 2, 3)` for the EKF is unchanged.
- **`_fit_extra`, per harmonic:**
  - robust noise from six offset bands;
  - significance gate (Legendre-0/-2 χ² with the fixed 60n Hz term projected out);
  - basis chosen by blocked CV among const, Leg-2 and splines with 1920/960/512/256/128/64 s knots;
  - joint LS with the fixed 60n Hz nuisance term, which is kept out of the template;
  - harmonics above Nyquist are skipped automatically.
- **State:** `HarmonicFit` records in `state.params["extra"]`. `template()` adds them, using e^{inφ} by successive products.
- **Other changes:** the footprint lists the extra bands, the version goes to 1.2, and MODEL.md is updated.
- **New tests** (`tests/test_extra_harmonics.py`):
  - harmonics 5 and 7 are removed;
  - a fixed 240 Hz tooth is not absorbed;
  - a burst in the protected window does not change the extra coefficients (rtol 1e-9).

**Not recommended.**
- High harmonics in the EKF: no measurable gain (Q2).
- Explicit sideband terms: negative CV (Q4).
- Changing the knots of n = 1–3:
  - CV with 8 s blocks prefers 128 s for H1 (held-out excess 0.54 → 0.34 noise units per sample at 60 Hz);
  - but the full-hour H1 60 Hz line excess worsens from 1.36 to 1.71;
  - with one event the evidence is mixed, so leave 64 s.

## Limitations

- One hour of one event. The set of kept harmonics will differ on other data, and the patch decides it per fit.
- No independent witness for n ≥ 4 (Q2).
- The 0.21 Hz modulation's microseism origin is a hypothesis.
- The H1 0.22 Hz PM (ΔlnL 29) is weak.
- L1 300 Hz keeps ~3 % of its power for an unknown reason.
- The in-sample numbers for the AM smoother are upper bounds; only the gap test (32 %) is an honest estimate.
- Timings are wall-clock on a shared machine.

## Figures (`mains-harmonics/`)

- `fig1_significance.png`: per-harmonic fitted power with tracked phase, with fixed phase, and the null maximum; kept harmonics are marked.
- `fig2_line_removal.png`: line excess v1.1 vs v1.2 per harmonic; ASD at L1 300 Hz and at H1 240 Hz, where the comb tooth stays.
- `fig3_knots_and_comb.png`: CV gain per coupling basis; fraction of a fixed comb tooth absorbed per basis.
- `fig4_L1_60Hz_modulation.png`: AM/PM spectra of the 60 Hz modulation with the SHO fit; block-wise peak frequency; the sidebands before and after the (in-sample) AM smoother.
- `fig5_phase_consistency.png`: phase differences between trackers that use different harmonic sets, against the posterior expectation.
