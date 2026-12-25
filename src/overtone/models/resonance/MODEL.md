---
name: resonance
stage: research
kind: noise
version: 1.1
---

# Resonance model

## Source (physics)
Narrow lines that are mechanical resonances driven by broadband forces.

- **Violin modes**: the fibre modes of the test-mass suspensions (~500 Hz and harmonics ~1000/1500/2000 Hz) and of the
  beam splitter (~300 and ~600 Hz).
- **Unidentified stochastic narrow lines**: H1 27.72, 28.21, 40.94/41.01 and 46.09 Hz, with FWHM 0.6–3 mHz,
  Q ≈ 1.4–1.9·10⁴ and coherence times of 100–550 s; L1 27.90 Hz (FWHM 1.4–1.7 mHz). A damped harmonic oscillator
  driven by white force noise has a Lorentzian line: centre f_j, full width at half maximum γ_j = 1/(π τ_j),
  stationary power σ_j².
- **The violin modes on GW150914** are better described as a coherent carrier plus a Lorentzian pedestal. The
  carrier's amplitude is constant to ~1 % over the hour (a rung-up high-Q mode, τ ≫ 1 h). The pedestal is 0.01–10 mHz
  wide and holds 10⁻⁵–10⁻³ of the mode's power: the mode's slow amplitude and phase noise.
- Also modelled: the H1 27.42 Hz hump (≥ 50 mHz wide, at the width bound: not a resonance, half of it is taken), the
  H1 59.52 Hz line (a near-coherent carrier, 0.48 Hz below the mains line, with no partner above 60 Hz), and the weak
  H1 35.71, 452.89 Hz and L1 19.69, 35.71 Hz lines.

Evidence: `docs/research/2026-12-24-uniform-r2a.md`.

## Model
Per band (one or more modes in [f_lo, f_hi]): the faded data's FFT is demodulated to a complex envelope y_k at
fsd Hz.

- The extraction is root-raised-cosine (roll-off 0.3), so white noise stays white after decimation.
- fsd is the smallest power of two ≥ 1 Hz with band width ≤ 0.7 fsd.
- The envelope is normalised by sqrt(2 S), with S the floor next to the band.

The observation model is

    y_k = h_k Σ_j a_{j,k} + e_k,   e ~ CN(0, R),   h_k = 1 + c g(t_k) (kinds ending in "g"; else h = 1)

with these kinds of mode:

- **C** (default): a carrier (fixed complex amplitude, broad prior 10 × mean |y|²) plus a Lorentzian pedestal at the
  same centre.
- **L**: a complex AR(1), a_{j,k} = ρ_j e^{iω_j} a_{j,k−1} + w, i.e. a Lorentzian. ρ_j = exp(−π γ_j / fsd),
  ω_j = 2π (f_j − f_c) / fsd, Var w = σ_j² (1 − ρ_j²).
- **F**: fixed sinusoids.
- **Cg / Lg / Fg**: the same, observed through the response component's gain wobble g(t), with c fitted by maximum
  likelihood. Only these kinds need the response state (`requires`).

C is the default because in round 2A, C, L and Cg tie on the stochastic lines (the carrier comes out ~0). On violin
bands Cg beats C held-out, but the two leave the same residue on the full data, and Cg is circular for the response
component's own reference modes.

**Template.** The template is Re[sqrt(2S) · env(t) · exp(2πi f_c t)], synthesised with the same root-raised-cosine,
where env = carrier + IFFT(G · FFT(u)).

- The carrier is the RTS-smoothed carrier states, times h for the g kinds.
- u is the band's envelope minus the carrier. Missing samples are filled first (v1.1, `gap_fill`): each interior
  gap (protected window plus fade and 1 s) by least-squares AR interpolation of u (an AR of `gap_fill` = 24 s of
  memory, fitted on the observed u of the hour; Janssen et al. 1986), the ends by the smoother's prediction. The
  series is zero-padded to 2n. See "Gap behaviour" for why not the smoother inside gaps.
- G = 1 − sqrt(R / (S_L + R)) is the square-root Wiener gain, with S_L the fitted Lorentzian spectrum. The residual
  spectrum is then |1 − G|² (S_L + R) = R: flat at the floor.
  - The smoother mean (G = S_L / (S_L + R)) would leave a Wiener notch: R² / (S_L + R) < R in the line core. With it,
    a naive PSD of the residual made H1 σ(36+36) appear 3.4 % better than it is (round 2A).
- G is zero outside the band's own interval [f_lo, f_hi]. Bands partition the frequency axis, so a neighbour's line
  inside this band's flat part is never taken twice. Without this, the backfitting sweeps over abutting census bands
  flip sign and multiply a shared line.
- **Over-subtraction safeguards** (added after the first notebook run). That run left 116 H1 bins inside resonance bands
  below half the floor (hour-mean PSD 0.01–0.3 × floor at H1 27.3–27.5, 507.9–508.4, 991.9–992.4 Hz and L1
  1510.5–1510.7 Hz). There, a loud, non-stationary mode's hour spectrum has narrower-than-Lorentzian skirts. The fit
  answers with a pedestal at the 50 mHz width bound and R at its lower bound, and G then takes 70–99 % of the floor
  around the line. In a forest of abutting census bands the effect fed back: each band's white level was measured
  partly on its neighbours' over-subtracted data. Three rules, none of which touches a band where the model fits:
  1. The white level `local_R` is measured on the band's own interval only.
  2. When R sits at its lower bound (0.5 × `local_R`: not identified), G uses min(`local_R`, the floor next to the
     band) instead.
  3. The model's total spectrum S_L + R is checked against the data's, both smoothed over 1/32 Hz. Where data / model
     is below 1 − 3/sqrt(k/2) = 0.73 (k = 240 bins of the 2n-point FFT; 3σ of the ratio for a correct model), the model
     is replaced by the data's smoothed spectrum. This only ever lowers G.

  Tested: a pedestal the data do not contain is not subtracted (`test_template_never_takes_more_than_the_data_shows`).

`ResonanceComponent.transfer(state)` exposes, per band:
- (frequency, gain = 1 − G): the residual's amplitude response to anything at that frequency;
- `carriers`: the fixed-amplitude modes.

## Parameters
Settings:

- `bands`: per detector, (f_lo, f_hi, kind); kind "off" disables a band. The defaults are:
  - H1: 27.25–27.89, 28.06–28.36, 40.65–41.21, 45.95–46.25, 59.40–59.65, 35.60–35.80 and 452.74–453.04 Hz;
  - L1: 27.73–28.05, 19.55–19.85 and 35.60–35.80 Hz;
  - all of kind C.
- `enabled`: a per-detector off switch.
- `census`: False by default. True or {ifo: bool} adds the per-run violin census (below).
- The census settings: `census_regions`, `census_kind` "C", `census_alpha` 1e-3, `census_min_excess` 0.1 Hz-eq,
  `census_budget` 400, `census_max_span` 0.4 Hz.
- `exclude`: per detector, bands the census must not touch (by hand).
- `exclude_from` (): names of earlier components whose fitted states' `occupied` bands the census leaves alone,
  built per run from their states (they become `requires`, so the driver passes their states as context). The
  generic pipeline uses ("mains", "calibration", "comb"): ±1 Hz around the tracked mains harmonics and ±(0.1 +
  0.02 n) Hz around its kept template-only harmonics (nothing where the mains gate found no line), ±0.1 Hz around
  each present calibration line, ±0.05 Hz around each kept comb tooth (±0.5 Hz for a tracked comb). With "mains"
  here the fixed mains rule below is replaced by the mains state's bands.
- Census only: `bands={}` (no fixed band for any detector) with `census=True`; the generic pipeline runs the census
  over 15–2040 Hz (`census_regions=((15, 2040),)`), so low-frequency lines of any run are found from the data (O2/O3:
  GW190521 H1 21.88 Hz, GW170104 H1 69.5 Hz, GW151226 L1 35.94 Hz), with the same derived threshold (Bonferroni over
  the searched bins: more bins, a slightly higher z).
- `census_max_group` (inf; the generic pipeline: 0.6 Hz, wider than any multi-line cluster outside the violin
  regions on GW150914, e.g. H1 27.39–27.75 Hz): a census group wider than this whose centre lies outside the
  violin regions is a broadband hump of the floor, not a line, and is left alone (`Census.broad` lists them). In the
  first generic GW150914 runs the full-band census split H1 74–79 Hz and L1 14.9–16.1 Hz into abutting 0.4 Hz bands
  (a 1 Hz limit dropped only H1 77.8–79.3 Hz):
  no gain in the uniformity metric (H1 60–300 Hz 5.01 → 4.99 Hz-eq), and the bands' in-window predictions changed
  from pass to pass (the run did not converge in 4 passes). Violin forests (L1 503/515 Hz) are still split.
- `mains_harmonics`: 20. Always excluded from the census are 60 n ± 1 Hz for n ≤ 3 and 60 n ± (0.1 + 0.02 n) Hz for
  4 ≤ n ≤ 20.
- `max_modes` 8 per band, `dll` 15, `fade` 0.5 s, `guard` 8 envelope samples (fit), `sweeps` 3.
- `template_guard` 0 envelope samples and `gap_fill` 24 s (v1.1): the template step's missing samples (within
  `template_guard` / fsd + 1 s of a faded sample) and the AR memory of the in-gap fill. `gap_fill=None` restores
  v1.0 (the smoother's prediction, and the fit's guard, in the template step).
- `workers` 1: the number of processes for the band fits. The result does not depend on it (tested).

State: `ResonanceState`, holding the `bands` (a list of `BandState`), `census` and `seconds`. Each `BandState` holds:

- the band: lo, hi, kind, source ("setting" or "census"), j0, fsd and scale;
- `fit`: a `ClusterFit` (kind, nu, gamma, power, R, c, ll);
- `envelope`: the template envelope;
- `variance`: the posterior variance of the smoothed envelope;
- `transfer`: (Hz from the band centre, G).

The template needs only the state. `footprint(ifo, fs=None)` is the maximum set: each band's root-raised-cosine support,
plus the census regions when the census is on.

## Fitting method
1. **Fade.** The protected samples and the segment's first and last sample are zeroed, with a 0.5 s raised-cosine fade
   of the usable samples next to them (`fade_gaps`). Then one rfft of the faded data.
2. **Census** (optional), on the faded data (`census.py`):
   - Welch spectrum: 64 s Blackman–Harris segments, 50 % overlap, using only segments with every sample usable.
   - Floor: a running median over 4 Hz, corrected for the median bias of Gamma(K_eff), K_eff = K / 1.06.
   - Significant bins: z = P / floor above the Gamma(K_eff) level whose false-alarm probability over all searched bins
     is `census_alpha`. On GW150914, K = 115 and z > 1.61.
   - Groups: bins closer than 0.2 Hz form a group; groups of excess < 0.1 Hz-eq are dropped. A group wider than
     0.4 Hz is split, at its widest gap or, for a contiguous forest, at the lowest z between its lines.
   - Bands: each group padded by 0.15 Hz (less where a neighbour is closer: bands never overlap; never into an
     `exclude` band: in the first generic GW170104 run the H1 35.71 Hz band was padded to 35.93 Hz over the
     35.90 Hz calibration line, and calibration and resonance traded that line between passes, 4–5 % template change
     per pass).
   - Cost cap: bands in decreasing excess up to `census_budget` (cost ∝ fsd · T · (m + 1)², m the significant peaks).
   - Tested: no false alarm on white noise.
3. **Envelopes.** Per band, the envelope is extracted. Samples within `guard` / fsd + 1 s of any faded sample, and of
   the ends, are missing for the fit: the Kalman filter makes no update there. The template step (sweeps ≥ 1) uses
   a narrower set, within `template_guard` / fsd + 1 s: its envelope is extracted with the band's own previous
   template in-painted into the faded samples (step 4), so the fade no longer pulls the envelope down next to
   the gap.
4. **Sweeps** (backfitting between bands):
   - Sweep 0: fixed sinusoids at the Welch peaks inside each band's own interval.
   - Sweep 1: greedy ML build of the band's kind, starting from the strongest peak.
     - Every peak above 10⁴ × floor goes in at once.
     - Each further candidate is added if the exact Kalman log-likelihood rises by more than `dll` = 15: 3 parameters,
       2Δln L = 30, p ≈ 1e-6 per candidate by Wilks.
     - Candidates come from a 1024 s Blackman–Harris Welch spectrum and are refined on the full-length DTFT.
   - Sweep 2: refit from the previous optimum.
   - In each sweep, a band sees rfft(w · (x − all templates)) plus its own previous template. The other bands are
     removed, and its own prediction is in-painted into the gaps.
5. **Hyperparameters**: L-BFGS-B on the exact Kalman likelihood. The central-difference gradient is one batched filter
   pass. Bounds:
   - centre ± 1.5 / T for carriers, ± max(20 / T, 5 mHz) for Lorentzians;
   - FWHM in [0.05 / T, 0.05 Hz];
   - R in [0.5, 2] × the local white level (median / ln 2 of the periodogram of the longest clean stretch, over the
     band's own interval).
6. **Template**: the smoother's carrier plus the square-root-Wiener filter of u, with the gaps of u filled by AR
   interpolation (Model).

`previous` is ignored: the fit is deterministic and a refit from scratch equals the driver's result (tested). No
held-out data are used in production: the kind is a setting, and model selection by held-out prediction was done in
round 2A only.

## Signal safety
- Nothing after step 1 reads a protected sample. The census only uses Welch segments without any faded sample, and the
  Kalman filter treats the guard as missing. The AR fill is fitted on, and interpolates from, observed envelope
  samples only; the in-painted template comes from earlier sweeps.
- A hard-edged burst of 1000 × the noise rms inside the protected window leaves all of these bit-identical
  (`np.array_equal`; seeds 0–2, with the census on and a carrier in the census region):
  - the census bands;
  - every hyperparameter;
  - the smoothed envelopes, inside and outside the window;
  - the template.
- With `exclude_from`, the exclusions come from the other components' states, which are themselves bit-identical
  under the burst (their own tests): with a fixed context state, census bands, hyperparameters and template are
  bit-identical (`test_exclude_from_protected_burst_bit_identical`), and in a backfitting run of mains (presence
  gate), calibration (presence gate) and the census-only resonance every template is (`tests/test_generic_burst.py`).
- On the real H1 hour, a GW150914-like chirp cut to the window leaves the template bit-identical (round 2A, and the
  table below).
- Inside the window the template is a prediction: v1.0 the smoother's across window + guard (~23 s for −4…+1 s),
  v1.1 the AR interpolation across window + fade + 1 s each side (~8 s). `BandState.variance` keeps the Kalman
  smoother's posterior variance over the fit's missing samples (an upper bound where a Lorentzian at the width
  bound stands in for a steady line, see "Gap behaviour"). For an SNR-24 36+36 M☉ chirp, the v1.0 prediction's 1σ
  error is 0.03 in matched-filter SNR, against ~0.08 if the lines were left in (round 2A).

## Signal absorption (injections; `docs/research/resonance-injections/inject.py`)
With the stochastic part subtracted, each band is a reduced-sensitivity band. The residual responds to anything
there with amplitude 1 − G (`transfer`), and G follows the fitted line spectrum, *including its Lorentzian skirts*.
For example, the 40.94 Hz line (35 Hz-eq, FWHM 2.5 mHz) is still 1.7 × the floor at ± 0.1 Hz, so G = 0.4 there. That is
right for the noise (the residual is flat), and it is also what happens to a signal.

**Method.** Sine-Gaussians A exp(−((t − t0)/τ)²) cos(2π f (t − t0)) at SNR 10 against the local floor, injected
outside the protected window (t0 = 1200 s and 2400 s; the two agree to ≤ 2.8 percentage points) into the GW150914
partial residual. The component is refitted with that line's band only. The value is the fraction of the signal's
amplitude the template takes, ⟨T(d + s) − T(d), s⟩ / ⟨s, s⟩, mean of the two t0.

| line | offset | τ = 0.5 s | τ = 2 s | τ = 8 s |
|---|---|---|---|---|
| H1 40.94 Hz (4 modes, FWHM 2.5 / 0.6 / 10 / 10 mHz, 35 Hz-eq) | centre | 22 % | 61 % | 86 % |
| | ± FWHM | 22 % | 61 % | 86–87 % |
| | −0.1 Hz / +0.1 Hz | 21 % / 21 % | 40 % / 44 % | 32 % / 46 % |
| H1 28.21 Hz (FWHM 1.5 mHz, 3.1 Hz-eq) | centre, ± FWHM | 6.2 % | 23 % | 57 % |
| | ± 0.1 Hz | 5.9 % | 12 % | 4.2–4.4 % |
| L1 27.90 Hz (FWHM 1.7 mHz, 0.45 Hz-eq) | centre, ± FWHM | 2.6 % | 10 % | 33 % |
| | ± 0.1 Hz | 2.5 % | 4.8 % | 0.7 % |
| H1 1004.54 Hz (census violin carrier, pedestal 0.01 mHz) | centre | 1.7 % | 6.6 % | 23 % |
| | ± 0.1 Hz | 1.6 % | 3.1 % | 0.2–0.3 % |

A short sine-Gaussian (τ = 0.5 s) has a bandwidth of ~0.6 Hz, so it is mostly outside the band, and loses 2–22 %. A
long one at a line loses most of its amplitude. A violin carrier (a fixed amplitude over the hour) takes ~23 % of a
τ = 8 s signal on its frequency, through the pedestal and the carrier estimate.

**GW150914-like chirp** (IMRPhenomD 36+36 M☉, SNR 24 against the median PSD, 15–1000 Hz, all default bands of the
detector). The value is the absorbed fraction of SNR², ⟨ΔT, h⟩_w / ⟨h, h⟩_w:

| detector | merger in the window | merger + 10 s | merger − 60 s | chirp SNR² inside the bands |
|---|---|---|---|---|
| H1 | 0 (max template change 2e-29: the waveform's taper starts 11 s before the merger, outside the window) | 1.3·10⁻⁴ | 5.3·10⁻⁴ | 6.5·10⁻³ |
| L1 | 0 (6e-29) | 1.0·10⁻⁵ | 6.9·10⁻⁵ | 1.5·10⁻³ |

The chirp cut hard to the window, alone and with a ×1000 burst, leaves the fit and the template bit-identical
(`window_cut.py`: states and template `np.array_equal` in H1 and L1). A chirp crosses a 0.5 Hz band in milliseconds, so the bands can take at most
their share of its SNR² (0.15–0.65 %), and they take 0.001–0.05 %. Broadband GW content stays protected. Narrowband
signals within a few tenths of a Hz of a fitted line do not: use `enabled={ifo: False}` or kind "off" for a band in
analyses that need them, and `transfer` to know where.

## Evidence
GW150914 (`Notebooks/smart_filters.ipynb`, pipeline response, mains, calibration, comb, resonance, signal, with the
census on).

- **Bands.** Fixed bands as in Parameters. The census found 91 bands per detector (H1: 86 with modes, 128 modes; L1:
  78, 130). The z threshold was 1.61 on 115 Welch segments.
- **Uniformity metric** (round-1 definition, hour-mean excess over the 4 Hz floor, from the gallery), without → with
  the resonance template:

  | | H1 | L1 |
  |---|---|---|
  | 15–60 Hz | 57.9 → 1.8 Hz-eq | 4.6 → 4.0 Hz-eq |
  | 300–1000 Hz | 2.2·10⁵ → 5.0 | 7.5·10⁵ → 32 |
  | 1000–2000 Hz | 6.5·10⁴ → 1.8 | 2.5·10⁵ → 11.9 |

  On the Gaussian null, |excess| ≤ 1.3.
- **Sensitivity** (64 s median PSD): H1 BNS range +0.31 % (+0.28 % floor-clipped), σ(36+36) +0.30 % (+0.27 %); L1
  +0.04 % / +0.03 %. The network SNR of the signal fit is 24.7 (24.5 without the resonance model and the PSD floor).
- **Largest PSD/continuum ratio in the residual**: H1 7.7 (raw 6·10⁵), L1 66 (raw 3·10⁶; the 515.9 Hz forest).
- **The H1 59.52 Hz line** is a near-coherent carrier (FWHM 0.18 mHz, pedestal 0.03 Hz-eq). Nothing double-fits it:
  the mains model has no term at 59.52 Hz, and the notebook checks that no mains harmonic, calibration line or kept
  comb tooth lies inside any resonance band.
- **Round-2A model selection** (held-out prediction) is in `docs/research/2026-12-24-uniform-r2a.md`.

## Gap behaviour (v1.1; `docs/research/2026-12-25-line-gap.md`)
The template must continue the lines across the protected window as the data do. Measured with a held-out fake gap:
a second protected interval of the same length placed off-source (+300 s), where the data are known; the residual's
band power in every fitted band, normalised by its off-source mean, averaged over the bands, within the gap ± 20 s
(1 = the off-gap level).

- **v1.0 failed.** Within the window, the guard (8 envelope samples + 1 s each side, ~23–32 s in all) and the fade, the
  template was the Kalman smoother's prediction. A Lorentzian prediction relaxes to the carrier within
  ~1 / (π γ). Where the C kind describes a steady but non-Lorentzian line (a slow drift or modulation) by a carrier
  plus a pedestal at or near the 50 mHz width bound, the prediction loses most of the line inside the gap while
  the square-root-Wiener template removes it outside. GW190517 H1 504.8 Hz and GW151226 H1 508.6 Hz were this.
- **v1.1** fills the gaps of u by AR interpolation, which continues such a line from both sides, and extracts the
  template's envelope with the own template in-painted, so the template guard can be 0 (only fade + 1 s missing).
- Synthetic regression test (`test_fake_gap_line_continued_across_the_gap`): a line wandering by ±0.03 Hz, gap ± 10 s
  band power / off-gap 70–86 (v1.0) → 1.1–1.7 (v1.1).
- Real data (fake gap +300 s, +600 s for GW190517 L1; saved v1.0 runs' partial residuals; `fakegap.py` in
  `docs/research/line-gap/code/`), band power within the gap ± 20 s, v1.0 → v1.1, and the level there without a gap:

  | | v1.0 | v1.1 | no gap |
  |---|---|---|---|
  | GW190517 H1 (104 bands) | 23.5 | 0.92 | 0.87 |
  | GW190720 L1 (68) | 162 | 0.98 | 0.86 |
  | GW150914 H1 (92) | 5.09 | 0.99 | 0.95 |
  | GW151226 H1 (94) | 2.05 | 1.12 | 0.99 |
  | GW151226 L1 (100) | 1.75 | 1.07 | 1.01 |
  | GW190517 L1 (68) | 1.46 | 1.01 | 0.97 |
  | GW150914 L1 (104) | 1.25 | 0.94 | 0.88 |

  What is left is mostly genuinely stochastic lines (GW151226 H1 40.94 Hz: FWHM 0.7–1.6 mHz, 6 × its off-gap
  level in v1.1, 18 × in v1.0). Single worst bands, v1.0 → v1.1: GW190517 H1 504.41–504.79 Hz 1223 → < 1.5,
  GW190720 L1 508.38–508.66 Hz 7638 → 4.5. `template_guard` 2 instead of 0 gives 0.94–1.16 on the same events.
- The other line components (mains, calibration, comb) do not drift across a gap: same test, fake-gap / no-gap
  within +10 % (their template change there is ≤ 5 % of the floor).

## Known limits
- The kind is fixed per band (C). Cg would remove more of the loudest violin modes' gain wobble in held-out tests, but
  it needs the response state and is circular for the response component's reference modes.
- Census bands are at most 0.4 Hz wide (fsd = 1 Hz), for cost. Dense forests (L1 515–516 Hz) are split between
  lines, and each band sees its neighbours only through the backfitting sweeps. With the over-subtraction safeguards,
  what the Lorentzian cannot describe there is left in: `footprint_check` ratio 118 at 515.94 Hz and 69 at 515.63 Hz.
- A few bins can still go below the floor, in the cores of the loudest non-stationary modes, where the 64 s median
  PSD of the residual is below its hour mean (GW150914, 64 s median Welch, 15–2000 Hz: 32 H1 bins below 0.5 × the 4 Hz floor, against 88 in the raw
  strain, most at H1 991.9 Hz; L1 111 against 133 raw, 7 of them inside resonance bands). The naive and floor-clipped
  σ(36+36) gains differ by 0.03 %.
- Cost: ~3–4 s per fixed band. The census takes 2–4 min per detector per pass on 8 processes (GW150914: 91 bands per
  detector; the resonance fit is 360–370 s per pass, and the notebook runs 24 min instead of 7). This is why the
  census is off by default.
- **PSD estimates downstream.** A PSD taken from the residual in a resonance band must not be used for data that still
  contain the line. The quick-look ringdown study (`docs/research/2026-12-24-ringdown.md`) found that SNR-8 ringdowns
  injected into data with the violins left in, but analysed with a PSD from resonance-cleaned data, come out with
  amplitude biases of +3.4σ (H1) and +11σ (L1). With a matching PSD the lines cost ≤ 2 % of SNR² and the bias is
  < 0.1σ.
  - In this framework the signal model is fitted on the residual of all noise models, so its data and PSD match.
  - Its PSD (signal v1.1) is also floored at 0.8 × its 4 Hz running median, so no notch can make the matched filter
    over-trust a line core.
  - Inside the protected window the template is a prediction. Its error variance is in `BandState.variance`, and it
    is not in the PSD; for GW150914 it is 0.03 in matched-filter SNR (Signal safety).
- Bands containing a tracked mains harmonic are left to the mains model. The census does not see the other models'
  lines except through `exclude` and `exclude_from` (the latter from their fitted states, per run).

## References
`docs/research/2026-12-24-uniform-r2a.md` (round 2A: the model, held-out selection of the kinds),
`docs/research/2026-12-24-uniform-r1.md`, `docs/research/2026-12-24-band59.md`,
`docs/research/2026-12-24-uniform-r2b.md`.
