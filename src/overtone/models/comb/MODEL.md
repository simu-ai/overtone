---
name: comb
stage: research
kind: noise
version: 0.2
---

# Comb model

## Source (physics)
Periodic disturbances: one waveform that repeats with period P = 1/spacing. Its spectrum is a comb of teeth at
k * spacing + offset. On GW150914 (docs/research/2026-12-24-combs.md):
- H1: the 16 Hz comb, the even teeth of the O1 "OMC length dither" 8 Hz comb. Its spacing is GPS-locked to
  1.6 ppb and it is stable over the hour; the folded waveform is a sharp pulse train. The odd 8 Hz teeth are
  present but weak (only a stacked detection).
- L1: the 0.99997 Hz comb with a +0.2507 Hz offset (a ~40 Hz wavelet once per 1.000026 s; not GPS-locked) and the
  1.9464 Hz comb (one short pulse per 0.5138 s) with sidebands at +-1, +-2 x 26.525 mHz (a 37.70 s modulation,
  asymmetric, growing with frequency: timing/FM-like). Both live below 60 Hz.
- L1: the "0.1 Hz grid" (OMC dither family): its lines sit at a*22.7 + b*25.6 Hz with a, b >= 0 only.
- Presence changes between hours: in three O1 hours the L1 1.9464 Hz comb is seen only in GW150914, the
  0.99997 Hz comb in GW150914 and GW151012 (not GW151226), the 0.1 Hz grid in all three. Hence the presence test.

## Model
`Re[ sum_k a_k exp(2 pi i (k * spacing + offset) t) ]` per comb. Each a_k is a fixed complex amplitude.
- A comb with sidebands is the same sum repeated at offset + m * sideband_spacing.
- With offset 0 the comb is a real periodic waveform g(t/P).
- With an offset it is g(t/P) times a carrier exp(2 pi i offset t).

The template is evaluated from a tabulated g (inverse FFT, oversampled 32x, linear interpolation), so it costs
O(n) per comb rather than O(n * teeth).

## Parameters
Settings:
- `combs` per detector: a list of candidate combs, each a dict with `name`, `spacing`, `offset`, optional
  `fmin`/`fmax` (fold only where the comb lives) and optional `sideband_spacing` + `sideband_orders`.
  The list is a prior: every comb is tested for presence in every segment. Defaults (GW150914 hour):
  - H1 `16Hz` (15-2000 Hz) and `8Hz-odd` (16 Hz spacing, +8 Hz offset; 15-2000 Hz);
  - L1 `1Hz+0.25` (0.999974419 Hz, +0.250694 Hz; 15-60 Hz), `1.9464Hz` (1.946428155 Hz; 15-60 Hz; sidebands
    at +1, +2 and -1 x 26.525 mHz) and `0.1Hz-grid` (0.1 Hz; 15-2000 Hz).
  - The -2 sideband of the 1.9464 Hz comb is dropped: in the research it was marginal (2 teeth, stack z 6.1,
    in-window prediction gain -4 +- 2).
  - Census candidates (docs/research/2026-12-24-o1-census.md), not cross-validated like the combs above:
    - H1 `1Hz+0.5` (1 Hz, +0.5 Hz, 15-50 Hz): the timing-LED comb, census z 3.1 / 2.9 / 8.7 in GW150914 /
      GW151012 / GW151226. On GW150914 all its significant teeth lie at or below 48.5 Hz; above 50 Hz a fold
      kept mostly noise, hence fmax 50 Hz.
    - L1 `11.985Hz` (11.98490 Hz, 15-40 Hz, i.e. teeth 2 and 3): strong in GW151226. The census spacing
      (11.98486 Hz, from 1/64 Hz spectra) was too coarse for an exact fold; a fine scan of the GW150914 lines
      at 23.96980 and 35.95474 Hz gives 11.98490 Hz, which is precise enough only for the first teeth.
    - The presence test makes a candidate that is not there cost nothing: an absent comb keeps no teeth.
  - **Spacing precision rule.** The fold is exact at the tooth frequency, so a candidate's spacing must be known
    to << 1/(2 k_max T) (in practice ~0.1/(k_max T): 2.6e-5 Hz / k_max on a 3840 s hour), and its offset to
    << 1/(2T). Otherwise tooth k is off by k * error and its power is lost or comes from a neighbouring line.
    Choose fmax so that k_max respects the rule.
- `fmin`, `fmax`: defaults for combs that do not set their own;
- `exclude` bands per detector: violin modes, +-10 mHz around calibration lines, and the H1 stochastic lines
  at 27.4-28.2 Hz (a fixed sinusoid cannot follow them; the 1 Hz + 0.5 Hz comb's 27.5 Hz tooth took leakage
  from a line at 27.50238 Hz);
- `mains_halfwidth`: teeth within 0.5 Hz of n*60 Hz are left to the mains model. A tooth exactly at n*60 Hz is
  kept, because mains v1.2 fits it as a nuisance and leaves it out of its template;
- `fade` (0.5 s) and `highpass` (10 Hz);
- `min_snr2` (1): shrinkage cut;
- presence test: `presence_p` (0.01), `min_sig_teeth` (2), `stack_z` (6);
- `min_separation` (3 bins of 1/T): a tooth this close to one an earlier comb kept is left to that comb (DFTs
  of sinusoids 1-3 bins apart share power over the used samples, e.g. L1 29.24947 vs 29.24995 Hz, 1.8 bins,
  ~19 % cross-talk);
- `decimate` (True): off-grid combs whose fmax is far below Nyquist are fitted on a band-limited decimated copy;
- `footprint_halfwidth` (0.05 Hz): `footprint(ifo, fs=None)` lists +-0.05 Hz around every tooth any candidate
  comb may fit (in its band, on its lattice, outside `exclude` and the mains bands; overlapping bands merged;
  teeth at or above Nyquist dropped when `fs` is given). It is the maximum set, a superset of what a fit keeps:
  in L1 the lattice grid alone puts ~2900 possible teeth in it, ~14 % of 15-2000 Hz. Its tolerances are looser
  than the fit's on purpose: the fit admits a tooth only within 0.25/T of the lattice and keeps it only if it is
  a local spectral peak, while the footprint (which has no T) uses exact lattice points and +-0.05 Hz bands.

State: `CombState.combs`, a list of `CombFit` per comb and sideband: name, spacing, offset, kept tooth indices,
shrunk complex amplitudes, SNR^2 before shrinkage, and the presence diagnostics (`present`, `n_allowed`,
`n_sig`, `n_null`, `stack_z`, `threshold`).

## Fitting method
1. Prepare the data:
   - zero the protected samples, before any filtering (they are replaced by zeros before anything else reads
     the data);
   - fade the usable samples next to them (raised cosine, 0.5 s);
   - taper the ends (2 s);
   - high-pass at 10 Hz. Without this step, the large low-frequency strain leaks through the gap into every tooth.
2. Only full-weight samples are used.
3. Every tooth's amplitude is the exact DFT, equal to the least-squares projection over the used samples, at
   k * spacing + offset (an exact epoch fold). When spacing * T and offset * T are integers (the H1 16 Hz, odd
   8 Hz and 1 Hz + 0.5 Hz combs and the L1 grid on the hour), the teeth and their null copies are read off one
   FFT of the prepared data by index: exact to float64 rounding, and fast. Off the grid, a chirp-z transform of a
   band-limited decimated copy is used (all off-grid default combs have fmax <= 60 Hz, so the copy is short). A
   chirp-z transform of the full-length hour is avoided: on 15.7 M samples it was up to 3.8 % off a direct DFT at
   2000 Hz, and 17x slower than the FFT.
   A binned fold is *not* used: at a non-integer number of samples per period, the bin occupancy is modulated in
   time and aliases low-frequency noise into high teeth.
4. The local noise per tooth is the median (and trimmed mean) of |a|^2 for the same comb rigidly shifted by
   +-7...23 bins of 1/T. Sideband spacings must therefore exceed ~25/T (26.5 mHz = 102/T on the hour).
5. Presence. A comb is present if either
   - at least `min_sig_teeth` allowed teeth exceed the threshold for a family-wise false-alarm probability
     `presence_p` (allowing for the noise being estimated from 11 copies: |a|^2/noise ~ F(2, 22)), and more
     teeth than in any of the shifted copies (each scored with leave-one-out noise); or
   - its stacked excess exceeds every shifted copy's and their median by `stack_z` standard deviations (many
     weak teeth). The stack is sum(min(snr2, threshold) - 1) over the allowed teeth without the `min_sig_teeth`
     loudest, for the comb and each copy alike; the deviation is the copies' robust spread, but at least
     sqrt(n) (the sd of n unit-exponential noise teeth). Without the drop and the clip, one unrelated line on
     one tooth (SNR^2 50 on a 6-tooth comb) made the comb present in 39 of 40 simulations; with them, 0 of 40.

   A sideband needs its main comb. An absent comb keeps no teeth and contributes nothing. On Gaussian noise,
   0 of 120 combs were declared present (measured with the earlier, looser stack test, without the drop and
   the clip: an upper bound on the current false-presence rate).
6. Each tooth of a present comb is multiplied by the positive-part James-Stein weight 1 - noise/|a|^2. Teeth with
   SNR^2 < 1 are dropped.
7. Leakage guard: a kept tooth must be a local peak of the hour's spectrum. If the DFT half a bin (1/2T) away on
   either side is larger, the power belongs to a line off the tooth (a sidelobe), and the tooth is dropped.
8. A tooth within `min_separation`/T of a tooth an earlier comb kept is not fitted (the earlier comb has it).

## Evidence
docs/research/2026-12-24-combs.md:
- blocked cross-validation (16 s blocks, 5 s windows): fold all teeth (shrunk) beats per-tooth "significant"
  sinusoids for H1 16 Hz (+354 +- 30) and the H1 odd teeth (+166 +- 32); for L1 only up to 60 Hz (+4018 +- 45 for
  the 1 Hz comb, +2886 +- 55 for the 1.9464 Hz comb with sidebands); for the grid, the a, b >= 0 lattice with
  significant teeth (+17 644 +- 102);
- in-window prediction with one extra 5 s protected window per fit (16 windows per detector): 98 % (H1) and
  99 % (L1) of the full-data fit's gain is predicted;
- sigma(36+36) +0.069 % (H1) and +0.38 % (L1); burst test: states identical to the bit;
- presence test: 0 of 120 false presences on Gaussian noise (with the earlier, looser stack test: an upper
  bound); 0 of 29 control combs present on three O1 hours;
- fit 44 s (H1) / 29 s (L1) on the hour; template 0.7 / 2.6 s.

In the framework (`Notebooks/smart_filters.ipynb`, order response, mains, calibration, comb, signal; converged
in 3 passes), every default candidate is present in the GW150914 hour:
- H1 16 Hz (75 significant, 104 teeth kept), 8 Hz-odd (stacked z 15.7, 52 kept), 1 Hz + 0.5 Hz (28 significant,
  32 kept, 15-50 Hz; its folded waveform is a pulse at the full second);
- L1 1 Hz + 0.25 Hz (36 kept), 1.9464 Hz (21) with sidebands +1, +2, -1 (22, 19, 12), the grid (94) and the
  11.985 Hz comb on teeth 2 and 3 (23.970 and 35.955 Hz, both significant; at most 1 in a shifted copy). The
  census had this comb in GW151226 only; here it is weak (<= 2.2e-23).
- BNS range +0.17 % (H1, 71.86 -> 71.99 Mpc) and +0.36 % (L1, 61.06 -> 61.29 Mpc); sigma(36+36) +0.18 % / +0.37 %.
- Fit about 11-14 s per pass for both detectors (on-grid combs read off one FFT; 80 s with chirp-z transforms).

Tests (`tests/test_model.py`, simulated white noise): recovery of teeth and a sideband with derived tolerances,
absent comb, sideband needs its parent, stacked weak comb, a lone line on one tooth does not make a comb present
(5 seeds), FFT fold = direct DFT (to float64 rounding), decimated = exact, leakage guard, near-coincident teeth,
lattice selection, footprint, the default catalogue, a save/load round trip through the driver, and the
protected-window test: a hard-edged
x1000 burst filling the window leaves every array of the state and the template identical to the bit
(seeds 0, 1, 2).

Open items:
- The leakage guard also drops weak real teeth: in a synthetic SNR^2 ~ 3 regime it keeps 38 % of the true teeth
  against 57 % without it, and the template MSE is ~12 % worse. That is conservative (it removes less), but the
  cross-validation gains above predate the guard and were not re-measured with it.

## References
- GWOSC O1 instrumental line lists (8 Hz OMC-dither comb, 22.7/25.6 Hz combination lines, 0.99997 Hz and
  1.9464 Hz combs).
- docs/research/2026-12-23-residual-lines.md.
