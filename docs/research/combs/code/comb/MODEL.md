---
name: comb
stage: research
kind: noise
version: 0.1
---

# Comb model

## Source (physics)
Periodic disturbances: one waveform that repeats with period P = 1/spacing. Its spectrum is a comb of teeth at
k * spacing + offset. On GW150914 (docs/research/2026-12-24-combs.md):
- H1: the 16 Hz comb. These are the even teeth of the O1 "OMC length dither" 8 Hz comb. The spacing is GPS-locked
  to 1.6 ppb. The odd 8 Hz teeth are present but weak.
- L1: the 0.99997 Hz comb with a +0.2507 Hz offset, and the 1.9464 Hz comb with sidebands at +-1, +-2 x 26.525 mHz
  (a 37.70 s modulation).
- L1: the "0.1 Hz grid". These lines sit at a*22.7 + b*25.6 Hz with a, b >= 0, so the whole family is periodic in
  10 s.

## Model
`Re[ sum_k a_k exp(2 pi i (k * spacing + offset) t) ]` per comb. Each a_k is a fixed complex amplitude.
- A comb with sidebands is the same sum repeated at offset + m * sideband_spacing.
- With offset 0 the comb is a real periodic waveform g(t/P).
- With an offset it is g(t/P) times a carrier exp(2 pi i offset t).

The template is evaluated from a tabulated g (inverse FFT, oversampled 32x, linear interpolation), so it costs
O(n) per comb rather than O(n * teeth).

## Parameters
Settings:
- `combs` per detector: (name, spacing, offset, sideband spacing or None, sideband orders);
- `fmin`, `fmax`;
- `exclude` bands per detector (violin modes, calibration lines);
- `mains_halfwidth`: teeth within 0.5 Hz of n*60 Hz are left to the mains model. A tooth exactly at n*60 Hz is
  kept, because mains v1.2 fits it as a nuisance and leaves it out of its template;
- `fade` (0.5 s) and `highpass` (10 Hz);
- `min_snr2`.

State: `CombState.combs`, a list of `CombFit` (name, spacing, offset, kept tooth indices, shrunk complex
amplitudes, SNR^2 before shrinkage).

## Fitting method
1. Prepare the data:
   - zero the protected samples, before any filtering;
   - fade the usable samples next to them (raised cosine, 0.5 s);
   - taper the ends (2 s);
   - high-pass at 10 Hz. Without this step, the large low-frequency strain leaks through the gap into every tooth.
2. Only full-weight samples are used.
3. Every tooth's amplitude is the exact DFT, equal to the least-squares projection over the used samples, at
   k * spacing + offset. All teeth are computed at once with a chirp-z transform, which is an exact epoch fold.
   A binned fold is *not* used: at a non-integer number of samples per period, the bin occupancy is modulated in
   time and aliases low-frequency noise into high teeth.
4. The local noise per tooth is the median (and trimmed mean) of |a|^2 for the same comb rigidly shifted by
   +-7...23 bins of 1/T.
5. Each tooth is multiplied by the positive-part James-Stein weight 1 - noise/|a|^2. Teeth with SNR^2 < 1 are
   dropped.
6. A tooth that coincides (within 1/2T) with a tooth already taken by an earlier comb is not fitted twice.

## Evidence
See docs/research/2026-12-24-combs.md: blocked cross-validation (16 s blocks and 5 s windows), in-window
prediction, sigma, and the burst test.

## References
- GWOSC O1 instrumental line lists (8 Hz OMC-dither comb, 22.7/25.6 Hz combination lines, 0.99997 Hz and
  1.9464 Hz combs).
- docs/research/2026-12-23-residual-lines.md.
