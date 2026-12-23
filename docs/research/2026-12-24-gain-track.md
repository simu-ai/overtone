# The common gain wobble on the GW150914 lines: a sensing-function track

Date: 2026-12-24. Status: research note. Follow-up #2 to `2026-12-23-residual-lines.md`. Nothing here is committed or wired into `src/`.

**Data.**
- GWOSC 4 kHz strain, H1 and L1, GPS 1126256896 + 3840 s.
- Calibration lines are measured in the raw strain. Violin modes are measured in the strain after the snapshot `mains` and `calibration` templates were subtracted.
- Hour statistics exclude ±30 s around the merger.
- The prototype estimator only zeroes the protected window (−4…+1 s, 0.5 s fade).

**Scripts and caches.** `/private/tmp/claude-501/s/888114121113/scratchpad/gain-track/`, which is ephemeral. Main scripts:
- `g1_cal.py`, `g2_xval.py`, `g3_violin_coupling.py`, `g5_fast.py`, `g6_coupling.py`, `g9_h1check.py`, `g10_model.py`, `g11_xval.py`, `g12_window.py`, `g14_final.py`;
- prototype library `gproto.py`;
- proposed code `proposal.diff`.

**Method in one line.** For each line, the complex baseband z(t) is divided by its own Legendre-6 envelope, giving the modulation m(t) = z/env − 1. The gain track g(t) is the mean in-phase m of the strong violin modes. The coupling of any other series to g is estimated with an instrumental-variable (split-half) estimator, c = CSD(g_A, m)/CSD(g_A, g_B), so noise in g does not bias it. Errors come from circular-shift nulls.

## Executive summary

1. **g is a fluctuation of the DARM sensing function (κ_C-like), not of the lines.**
   - The four O1 calibration lines see exactly the coupling a sensing-gain change predicts: c = 1/(1+G(f)).
   - Near 35 Hz the coupling is complex with |c| ≈ 1, at phase +69…+79° (H1) and +110…+116° (L1). The earlier "0.2–0.35 / negative" couplings were only the real parts of these.
   - Solving for the loop gain gives G(36.7 Hz) = 1.08∠−129° (H1) and G(34.7 Hz) = 1.85∠−145° (L1).
   - That implies a unity-gain frequency of **39 [36, 41] Hz (H1)** and **51 [48, 53] Hz (L1)**. The published O1 value is "≈ 50 Hz".
   - The ESD line (x_T) and the Pcal line beside it carry the same modulation. Test-mass actuation (κ_T) fluctuations are therefore not seen.
   - A coupled-cavity-pole share is not required (L1 best δln f_c/δln κ_C = 0.18; 1 is disfavoured).
2. **In L1, g acts on displacement-like signals only, not on the sensing noise.** At 10–250 mHz modulation frequencies:

   | Quantity | Coupling to g |
   |---|---|
   | shot-noise floor 600–950 Hz | 0.07 ± 0.15 |
   | shot-noise floor 1100–1400 Hz | 0.19 ± 0.12 |
   | Pcal 331 Hz | 0.89 ± 0.08 |
   | violins | ≈ 1 |
   | 80–300 Hz floor | 1.32 ± 0.24 |
   | 180 Hz mains harmonic | 1.30 ± 0.16 |
   | 60 Hz mains line | 0.37 ± 0.33 (would be 1.12 if displacement-coupled) |

   - A plain rescaling of the whole output (coupling 1 everywhere) is excluded at about 6σ.
   - This is what a physical optical-gain change does.
3. **g is faster and larger than the 16 s analysis showed, in L1.**
   - L1: common modulation is present up to ≥ 0.5 Hz, about **0.8 % rms** at 1 s resolution (0.40 % at 16 s).
   - H1: about 0.3 % rms, almost all below 0.06 Hz.
   - The cross-validated estimate from the calibration lines alone agrees with the violin estimate: r = 0.72–0.79 (L1) and 0.56–0.67 (H1) at 1-minute smoothing.
   - The calibration lines are about 5× noisier per sample, so the violins should drive g and the calibration lines check it.
4. **H1 is less clean.**
   - For slow modulation (2–10 mHz), the H1 noise floor *does* follow g (600–950 Hz: 1.16 ± 0.27). This looks like a reconstruction-side rescaling.
   - For faster modulation (10–250 mHz), the H1 35 Hz lines do *not* follow g (−0.07−0.07i ± 0.19 vs 0.40+1.05i expected).
   - Both are unexplained. They are flagged as hypotheses, not built into the recommendation.
5. **Recommendation: a per-template modulation input, not a strain-level correction.**
   - A `response` component estimates g(t) per detector from isolated violin lines on unprotected samples, and in-paints it across the protected window. Line components declare `requires = ("response",)` and multiply their complex envelope by (1 + c·g(t)).
   - The coupling c is 1 for lines above ~200 Hz. For calibration and mains lines it is fitted per line (complex).
   - Dividing the strain by (1 + g) would imprint a −g modulation (0.8 % rms in L1) onto the shot noise, because the noise is *not* modulated.
   - The driver stays additive. The change is a `requires`/`context` hook (`proposal.diff`).
6. **Prototype result.**
   - Leave-one-out violin residuals drop **3–8×**. L1 1012.25 Hz: 27.9 → 3.6 narrow-band, 17.2 → 2.1 wide-band (± 0.125 Hz).
   - The L1 Pcal 331 Hz residual goes from 1.46 to 1.12 (narrow) and from 1.31 to 1.04 (wide), i.e. to noise.
   - The 35 Hz lines improve by 15–20 %.
   - A hard-edged burst in the protected window changes g and the templates by **exactly 0**. Without gating, the same burst moves g by up to 40 % (H1) / 325 % (L1).
7. **Effect on GW150914 is negligible but quantifiable.** The signal is scaled by 1 + g(t_m)/(1+G(f)). Per 0.3 % of g:

   | | Amplitude | Phase |
   |---|---|---|
   | H1 | +0.29 % | +1.3 mrad |
   | L1 | +0.28 % | +1.5 mrad |

   - At the merger, g is +0.05 ± 0.12 % (H1) and −0.66 ± 0.76 % (L1); L1 is in-painted and essentially unpredictable at its own rms.
   - The resulting changes are ΔSNR ≈ +0.01 (H1) and −0.08 ± 0.10 (L1), and phase −3 ± 4 mrad (L1). That is far below O1 calibration uncertainty (~10 %, 10°).

## 1. Estimating g(t), and how well two independent estimates agree

**Calibration lines in h(t)** (`g1_cal.py`, 16 s samples, relative noise per quadrature):

| Detector | x_T (ESD) | Pcal1 | x_ctrl | Pcal2 (331) | Pcal 1083 |
|---|---|---|---|---|---|
| H1 | 35.9 Hz, 0.47 % | 36.7 Hz, 0.43 % | 37.3 Hz, 16 % | 0.60 % | 2.1 % |
| L1 | 35.3 Hz, 0.53 % | 34.7 Hz, 0.46 % | 33.7 Hz, 190 % | 0.35 % | 2.7 % |

- The x_ctrl lines are 40× (H1) and 400× (L1) weaker than x_T in h(t), because the reconstruction includes the control signal. They survive only through response-model mismatch.
  - Consistent with that, the H1 37.3 Hz line couples to g with c = −33 + 6i. Its amplitude is ≈ 3 % of the injection, and it moves by the full −δ/(1+G) of the injection.
  - It is a very sensitive but weak probe. It is not used further.
- **The 1083 Hz lines are too weak for g** (2–3 % per 16 s). Their couplings (0.65–0.9 ± 0.4) are consistent with 1 but uninformative.

**Violin estimate** (8 H1 / 6 L1 strongest stable violins, 16 s samples):

| Detector | Lines | rms | Split-half r | Noise of the mean |
|---|---|---|---|---|
| H1 | 8 | 0.31 % | 0.91 | 0.066 % |
| L1 | 6 | 0.40 % | 0.97 | 0.053 % |

- Leave-one-out complex couplings of each violin to the others are 0.87–1.15, with a small positive imaginary part of +0.02…+0.14 (≈ 5°).

**Time resolution** (`g5_fast.py`, pairwise cross-spectra of isolated violins at 1 s (L1) / 2 s (H1); fig1, bottom left). Common rms per modulation band:

| Detector | 0–10 mHz | 10–30 | 30–60 | 60–100 | 100–150 | 150–200 | 200–300 | 300–500 |
|---|---|---|---|---|---|---|---|---|
| H1 | 0.21 % | 0.14 % | 0.09 % | 0.09 % | 0 | 0 | — | — |
| L1 | 0.27 % | 0.26 % | 0.44 % | 0.45 % | 0.20 % | 0.16 % | 0.22 % | 0.13 % |

- The quadrature (phase) common mode is ≤ 0.09 % in every band.
- L1 therefore has ≈ 0.8 % rms of in-phase gain modulation in total. Half of it is invisible at 16 s sampling.
- **Neighbour lines must be modelled inside the baseband.** For example, L1 499.60 Hz has a line 0.0708 Hz away. Without modelling, it injects a 5 % "modulation" at 60–100 mHz, and a fast g then *worsened* the wide-band residual 4×.
  - The estimator now fits up to four neighbours (Legendre-2 envelopes) jointly with each reference line.

**Trade-off** (`g8_smooth.py`). The fast g is low-passed at various cutoffs and used in the gain-aware fit. The table gives the wide-band residual (± 0.125 Hz) / noise:

| Cutoff | 0.015 Hz | 0.03 | 0.06 | 0.12 | 0.25 | 0.5 |
|---|---|---|---|---|---|---|
| L1 1012.25 Hz (static 17.2) | 12.3 | 9.9 | 4.5 | **2.1** | 1.9 | 1.9 |
| L1 503.11 Hz (static 34.2) | 26.5 | 22.3 | 13.9 | 10.0 | 9.8 | 9.8 |
| H1 995.64 Hz (static 4.4) | 2.7 | **2.2** | 2.3 | 2.4 | 2.4 | — |

Chosen configuration:

| Detector | Sampling | Low-pass | Why |
|---|---|---|---|
| L1 | 1 s | 0.12 Hz | g is fast and the violins are strong |
| H1 | 2 s | 0.03 Hz | H1 has little power above 0.06 Hz; faster cutoffs only add noise |

**Cross-validation** (`g11_xval.py`; fig1). This is a g from the calibration lines only:
- Pcal2 is taken with c = 1. The two ~35 Hz lines are divided by their complex coupling.
- Each coupling is learnt on one half of the hour and tested on the other.
- The lines are combined with inverse-variance weights.

| Smoothing | L1 r | L1 rms(cal − violin) | H1 r | H1 rms(cal − violin) |
|---|---|---|---|---|
| < 4 mHz (~2 min) | 0.71 / 0.64 | 0.24 / 0.22 % | 0.52 / 0.68 | 0.37 / 0.19 % |
| < 8 mHz (~1 min) | 0.79 / 0.72 | 0.27 / 0.25 % | 0.56 / 0.67 | 0.39 / 0.26 % |
| < 30 mHz | 0.63 / 0.71 | 0.47 / 0.39 % | 0.51 / 0.54 | 0.48 / 0.41 % |

The disagreement is dominated by calibration-line noise (the calibration-line g rms exceeds the violin g rms by the expected noise). The two independent estimates track the same quantity. The violins are the better sensor by about 5× per sample.

## 2. Physical model: the O1 response function

**Response function.** From Tuyenbayev et al. 2017 (arXiv:1608.05134):
- R = (1+G)/C, with G = C·D·A.
- C = κ_C·Q/(1 + i f/f_c), with nominal f_c = 341 Hz (H1) and 388 Hz (L1).
- A = κ_PU(A_P + A_U) + κ_T·A_T.
- Lines (Table 1 there): x_T 35.9 / 35.3, Pcal1 36.7 / 34.7, x_ctrl 37.3 / 33.7, Pcal2 331.9 / 331.3 Hz.
- O1 h(t) incorporated scalar κ corrections; the cadence and averaging of that correction are not public in what I found.

**How each line moves.** Linearising the reconstruction h_rec = d_err/C₀ + A₀·d_ctrl about the reference model, a fractional sensing change δ and an actuation change ε_A give:

| Line or signal | Fractional modulation |
|---|---|
| Pcal lines, GW, violins (any displacement) | [δ − G·ε_A]/(1+G) |
| x_T line | the same, plus ε_T |
| x_ctrl line | −δ/(1+G) × (injection / line), i.e. huge relative modulation, as observed |
| sensing noise (shot noise) referred to h | 0 for a physical δ above the UGF; 1 if the reconstruction rescales the sensing path |

**Fit** (`g2_xval.py`, `g3_violin_coupling.py`, `g10_model.py`; fig2). Coupling to violin g, 16 s analysis, ±1σ per component:

| | H1 | L1 |
|---|---|---|
| x_T | 0.24 + 1.22i ± 0.12 | −0.32 + 0.90i ± 0.10 |
| Pcal1 | 0.40 + 1.05i ± 0.13 | −0.37 + 0.76i ± 0.10 |
| ⇒ G at Pcal1 | 1.08 ∠ −129° | 1.85 ∠ −145° |
| UGF (power-law G, slope from Bode phase) | 39 [36, 41] Hz | 51 [48, 53] Hz |
| x_T − Pcal1 coupling (= ε_T per unit g) | −0.16 + 0.17i ± 0.18 | 0.04 + 0.13i ± 0.14 |
| x_T − Pcal1 rms (re/im) vs noise | 0.64 / 0.68 % vs 0.64 % | 0.58 / 0.61 % vs 0.70 % |
| Pcal2 331 Hz | 1.00 − 0.06i ± 0.13 | 0.76 − 0.08i ± 0.06 (0.89 ± 0.08 at 10–250 mHz) |
| best f_c share β = δln f_c / δln κ_C | 0.54 (unconstrained: χ² 136 vs 141 at β = 0, dof 17) | 0.18 (χ² 123 vs 131 at β = 0, 170 at β = 1, dof 13) |

**Reading.**
- A single real sensing gain δ(t) explains the frequency dependence: ≈ 1 above 300 Hz, and the complex, gain-peaked 1/(1+G) near the UGF.
- No actuation term is needed. Correlated κ_T/κ_C ≲ 0.4 (2σ), and there is no uncorrelated excess in the x_T − Pcal1 difference.
- The f_c share is not required. The χ² of the violin couplings is ~9× its dof, because individual violins have their own envelope physics. With that scaling, β = 1 is disfavoured at ~2σ in L1 only.
- The L1 UGF matches the published ~50 Hz. The H1 value (39 Hz) is plausible but not checked against a reference.

**Caveat (H1).** g9 splits the coupling into modulation bands and halves of the hour. For H1, the 35 Hz lines follow g at 2–10 mHz (Pcal1 0.57+1.48i / 1.17+1.46i in the two halves). At 10–60 mHz they do not: −0.8−0.8i and +0.8−0.2i, inconsistent between halves. Pcal2 keeps c ≈ 1 throughout.

So H1's faster modulation affects ≥ 331 Hz but not 35 Hz in the κ_C way:
- f_c would predict ≈ 0.66 + 0.33i at 331 Hz (observed 1.04 − 0.42i ± 0.25).
- κ_C would predict 0.4 + 1.05i at 35 Hz.

H1 likely has a second driver. **Not established.**

## 3. Does g modulate the noise floor and the mains lines? H1 vs L1

**Method.** The amplitude coupling is half the log-power coupling. The noise floor is the median |STFT|² over a band, in 1 s (L1) / 2 s (H1) segments, so lines do not bias it. Mains lines use |z| only, because their phase wanders. Numbers are inverse-variance combined over the bands (`g6_coupling.py`, `g13_combine.py`; fig3).

| | L1 10–250 mHz | L1 2–10 mHz | H1 10–250 mHz | H1 2–10 mHz |
|---|---|---|---|---|
| floor 80–300 Hz | 1.32 ± 0.24 | 0.96 ± 0.45 | 0.79 ± 0.48 | 1.00 ± 0.32 |
| floor 300–480 Hz | 0.22 ± 0.19 | 0.05 ± 0.33 | **3.18 ± 0.49** | 1.94 ± 0.38 |
| floor 600–950 Hz | **0.07 ± 0.15** | −0.08 ± 0.18 | 0.06 ± 0.27 | 1.16 ± 0.27 |
| floor 1100–1400 Hz | 0.19 ± 0.12 | 0.41 ± 0.27 | −0.02 ± 0.32 | 0.93 ± 0.23 |
| floor 1550–1900 Hz | −0.35 ± 0.22 | 1.20 ± 0.28 | 1.19 ± 0.44 | 1.55 ± 0.50 |
| mains 60 Hz | 0.37 ± 0.33 | (−3.1 ± 2.4) | −0.58 ± 0.22 | 2.42 ± 0.37 |
| mains 120 Hz | 3.1 ± 1.5 | 4.0 ± 2.9 | −4.1 ± 1.5 | 3.2 ± 1.5 |
| mains 180 Hz | **1.30 ± 0.16** | 0.96 ± 0.22 | −3.8 ± 1.1 | 0.5 ± 0.8 |
| Pcal 331 Hz | 0.89 ± 0.08 | 0.92 ± 0.12 | 1.04 ± 0.25 | 1.40 ± 0.22 |

Predictions for a displacement-coupled line: Re[1/(1+G)] = 1.12 / 1.22 / 1.11 at 60 / 120 / 180 Hz (L1) and 1.09 / 1.11 / 1.07 (H1).

**L1 is clean.**
- The shot-noise floor (600–1400 Hz) is not modulated, while every displacement-like quantity is: Pcal, violins, and the 80–300 Hz floor.
- That excludes an output-side rescaling (e.g. a noisy, applied κ_C correction) as the L1 mechanism. It also says the L1 80–300 Hz noise is displacement noise.
- The L1 180 Hz mains harmonic enters as displacement (1.30 ± 0.16 vs 1.11).
- The 60 Hz line does not (0.37 ± 0.33 vs 1.12, 2.3σ). This is consistent with 60 Hz coupling at the readout/electronics.
- Hypothesis: different coupling paths for the fundamental and the 3rd harmonic (e.g. magnetic onto the test-mass actuators for 180 Hz).

**H1.**
- At slow modulation (2–10 mHz) all H1 floors follow g with coupling ≈ 1. That would be an output-side scaling: for example, a slowly applied κ correction in the reconstruction, or common non-stationarity.
- At 10–250 mHz the 600–1400 Hz floor does not follow g.
- The H1 300–480 Hz floor tracks g 2–3× more strongly than the lines do. Something in that band (beam-splitter violin region, scatter?) shares the driver.
- H1 mains couplings change sign between bands (+2.4 slow, −0.6 / −4 / −4 fast). That is not a multiplicative response; it is perhaps a shared alignment driver. **Do not apply g to H1 mains.**

**H1 vs L1.**

| Smoothing | r | 95 % null | 99 % null |
|---|---|---|---|
| < 8 mHz | +0.27 | 0.28 | 0.31 |
| < 30 mHz | +0.21 | 0.20 | 0.23 |

This is independent at 99 %, marginal at 95 %, and consistent with the previous r = 0.16. A shared artefact of the identical processing (gap handling, detrending) is the first thing to rule out before reading anything into it.

## 4. Framework design

Three options were considered.

**(a) Strain-level correction before the additive models: data/(1 + g ⊛ 1/(1+G)).**
- It is wrong here. In L1 the sensing noise is *not* modulated, so the correction would *create* a −g modulation of the shot-noise floor (0.8 % rms, up to 0.5 Hz).
- It needs a loop model G(f).
- It would rescale the signal inside the protected window by an in-painted g that, in L1, is unknown to ±0.76 %.
- This is a calibration-pipeline job (κ correction), not a smart-filter job.

**(b) A "gain" component whose template is g·Σ(other line templates).**
- Additive bookkeeping is kept, but the component needs other components' per-line analytic templates and their couplings.
- It needs the current templates of other components inside its fit. That breaks the "fit sees only its partial residual" contract, and it couples components in the backfitting loop.

**(c) Recommended: a per-template modulation input.**
- **`response` component.** It estimates g(t) per detector:
  - inputs: isolated strong violin lines (L1 499.60, 503.11, 1012.25, 1014.73, 1017.81; H1 991.75, 995.65, 998.81, 1472.45, 1484.08 Hz);
  - for each line: complex baseband at 1 s / 2 s; a joint Legendre-6 envelope plus neighbour lines; then m = Re[z/env] − 1; the per-line m are averaged;
  - masking: only samples whose kernel avoids the faded protected window are kept;
  - output: g is linearly in-painted across the protected window and low-passed at 0.12 / 0.03 Hz;
  - template: zero.
  - It uses the data's lines directly, so it needs no other component and can be fitted first.
- **Line components** declare `requires = ("response",)`. They receive the response state in `fit(segment, previous, context)` and copy it into their own state, so `template(state, segment)` and `Decomposition.load` are unchanged.
  - Template: Re[a_k(t)·(1 + c_k·g(t))·e^{iω_k t}], with c_k = 1 for violins and lines above ~200 Hz.
  - For calibration lines, c_k is a fitted complex coupling. It should be fitted against a g low-passed to ≤ 0.016 Hz: with the fast g, errors-in-variables shrank the fitted coupling to 0.1–0.4 (seen in `g7`).
  - For the mains, c_n is fitted per harmonic and per detector (≈ 1.3 at L1 180 Hz, ≈ 0 at L1 60 Hz, none in H1).
- **Driver.** Two small changes:
  - check that required components come earlier in the list;
  - pass `context={name: states[name]}` to `fit_event`.
  - The decomposition stays exactly additive (data = Σ templates). Backfitting is unchanged because the response template is zero.
- `proposal.diff` (scratch) contains:
  - the `component.py` and `driver.py` hooks;
  - a gain-aware `CalibrationComponent`, which also adds the missing x_ctrl lines H1 37.3 / L1 33.7 Hz;
  - a `ResponseComponent` skeleton whose estimator is `gproto.estimate_g`.

**Signal.** The GW signal is scaled by the same response change: h_obs(f) = h(f)·[1 + g(t_m)/(1+G(f))].
- The SNR-weighted average of 1/(1+G) over the 36+36 M☉ template is 0.97 + 0.42i (H1) and 0.93 + 0.51i (L1). The weight centroid is 111–120 Hz. |1/(1+G)| peaks at 1.29 (53 Hz) and 1.74 (58 Hz).
- Per 1 % of g: amplitude +0.97 % / +0.93 %, phase +4.2 / +5.1 mrad.
- At the merger:
  - H1: g = +0.05 ± 0.12 %, so ΔSNR ≈ +0.01.
  - L1: g = −0.66 ± 0.76 %, so ΔSNR = −0.08 ± 0.10 and Δφ = −3 ± 4 mrad.
  - The L1 in-paint error over the 13 s gap equals the rms of g: the fast part cannot be predicted across the window.
- **Recommendation for the signal:**
  - Do not apply g to the signal template by default. It is a 0.3–0.8 % calibration systematic, far inside the O1 ±10 % / 10° budget, and in L1 it is not even predictable at t_m.
  - Do record g(t_m) ± in-paint error in the response state as a diagnostic.
  - Optionally give the signal component `requires=("response",)` for studies that want the deterministic factor.
- **Signal preservation is unaffected.** g is estimated without protected samples, and the line templates inside the window are predictions from the in-painted g.

## 5. Prototype

`gproto.py` and `g14_final.py` (fig4) implement it as follows:
- g is estimated as recommended, leave-one-out for the reference lines.
- Line fits use the prepared data (protected window zero-filled, ends tapered, 10 Hz high-pass) on samples ≥ 2 s from the window.
- Templates are Re[a(t)(1 + c g(t)) e^{iωt}] with Legendre-6 a(t). c = 1 except for the 35 Hz lines, whose complex c comes from the 16 s analysis.
- Score: residual power / (expected noise) in a band of FWHM 1/16 Hz ("narrow") and 1/4 Hz ("wide") at the line, outside ±30 s of the merger. 1 = noise.

| Line | Static narrow → gain-aware | Static wide → gain-aware |
|---|---|---|
| H1 991.75 / 994.28 / 995.64 / 998.80 | 10.1→2.95, 5.8→1.84, 10.5→3.16, 9.4→2.94 | (neighbours dominate), 3.05→1.89, 4.40→2.24, (neighbours) |
| H1 994.65 / 997.89 / 1472.45 / 1484.08 | 3.3→1.57, 6.9→2.28, 3.6→1.54, 2.9→1.50 | 1.55→1.21 (1484) |
| H1 Pcal 331.9 / 1083.7 | 1.16→1.03, 0.99→0.98 | 1.11→1.07 |
| H1 Pcal 36.7 / x_T 35.9 | 3.11→2.59, 2.46→1.98 | 1.96→1.86, 1.77→1.67 |
| L1 499.60 / 503.11 | 83.6→27.1, 62.5→24.5 | (neighbour), 34.2→10.0 |
| L1 1012.25 / 1014.73 / 1017.81 / 1024.51 | 27.9→3.61, 21.3→2.98, 15.2→2.41, 10.9→3.28 | 17.2→2.09, 13.5→2.56, 10.7→2.49, 8.1→3.07 |
| L1 Pcal 331.3 / 1083.1 | 1.46→1.12, 1.05→1.04 | 1.31→1.04, 1.01→1.01 |
| L1 Pcal 34.7 / x_T 35.3 | 2.11→1.80, 2.06→1.73 | 1.32→1.17, 1.54→1.37 |

What is left:
- L1 499.6 and 503.1 Hz keep a factor 25 of their own non-gain envelope variation.
- The 35 Hz lines keep 1.7–2.6. The low-frequency continuum there is non-Gaussian, and H1 has the unexplained fast component of §2.
- Wide scores marked "neighbours" are dominated by unfitted adjacent lines, not by these fits.
- None of this moves σ(36+36) measurably: the lines are outside the band or already near noise.

**Protected-window independence** (`g12_window.py`).
- Injection inside the window: white noise of 10⁻¹⁸ over −3…−1 s plus a 10⁻¹⁷ step pair at ±0.5 s.
- With the gating, g and the gain-aware templates of the strongest violin and Pcal2 change by **exactly 0** in both detectors.
- Control without gating: max |Δg| = 40 % (H1) / 325 % (L1). The test therefore has power.
- g is missing over 18 s (H1) / 13 s (L1) around the merger and is in-painted there. The in-paint error, estimated from fake gaps of the same length elsewhere, is 0.12 % (H1) and 0.76 % (L1) rms.

## Limitations

- **One event, one hour per detector.** The loop-gain values, the f_c share and all the "not modulated" results are single-hour measurements. The H1 anomalies are open:
  - slow output-like scaling;
  - fast modulation not seen at 35 Hz;
  - the 300–480 Hz floor coupling of 3;
  - mains couplings that change sign.
- **The loop model is a one-point power law** (|G| ∝ f^−n with n fixed by the phase), anchored at the 35 Hz lines. It is good near the UGF and crude below 30 Hz. It is used only for the signal-effect estimate and the mains predictions.
- **What O1 h(t) did is not known here.** Whether, and with what averaging, the O1 h(t) applied κ_C/κ_T corrections at these times could not be confirmed from public sources. The H1 slow-scaling hypothesis depends on it. The GWOSC release does not include the κ channels needed to test it directly.
- **Errors come from circular-shift nulls** of the instrumental-variable estimator over ≈ 20–200 independent spectral bins per band. The lowest band (2–10 mHz) has few independent bins and is the least reliable.
- **The violins define g.** "Coupling 1" therefore means "same as the violins". Any frequency-independent difference between violins and the true sensing change would not be visible.

## Figures

- `gain-track/fig1_gain_tracks.png`: g(t) for H1 and L1 (fast and 1-minute violin estimates, cross-validated calibration-line estimate); common-mode spectrum; g across the protected window with in-paint error.
- `gain-track/fig2_coupling_model.png`: complex couplings of the calibration lines and violins with the fitted 1/(1+G(f)) loop model; response change per unit g vs frequency.
- `gain-track/fig3_floor_mains.png`: noise-floor and mains-harmonic couplings to g in the fast and slow modulation bands. 0 = not modulated, 1 = like the lines.
- `gain-track/fig4_prototype.png`: L1 1012.25 Hz violin and 331.3 Hz Pcal residual spectra, static vs gain-aware; residual/noise for every tested line.
