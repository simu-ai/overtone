---
name: comb
stage: research
kind: noise
version: 0.4
---

# Comb model

## Source (physics)
Periodic disturbances: one waveform that repeats with period P = 1/spacing. Its spectrum is a comb of teeth at
k * spacing + offset. On GW150914 (docs/research/2026-12-24-combs.md):
- H1: the 16 Hz comb, the even teeth of the O1 "OMC length dither" 8 Hz comb. Its spacing is GPS-locked to
  1.6 ppb and it is stable over the hour; the folded waveform is a sharp pulse train. The odd 8 Hz teeth are
  present but weak (only a stacked detection).
- L1: the 0.99997 Hz comb with a +0.2507 Hz offset (a ~40 Hz wavelet once per 1.000026 s; not GPS-locked) and the
  1.9464 Hz comb (one short pulse per 0.5138 s), whose timing wanders (docs/research/2026-12-24-comb-phase.md):
  a 37.70 s cycle (the delay drifts slowly by ~5 ms, falls to ~-12 ms, resets by ~+25 ms within ~1.2 s and
  relaxes; the gain drops to 0.43 at the knots, 0.14 interpolated, at the reset) plus a slow random walk (rms 3 ms over the hour). In a fixed fold
  the cycle shows as asymmetric sidebands at +-1, +-2 x 26.525 mHz that grow with frequency (a sawtooth-like delay
  ramps each tooth's phase, like single-sideband modulation). Both combs live below 60 Hz.
- L1: the "0.1 Hz grid" (OMC dither family): its lines sit at a*22.7 + b*25.6 Hz with a, b >= 0 only.
- Presence changes between hours: in three O1 hours the L1 1.9464 Hz comb is seen only in GW150914, the
  0.99997 Hz comb in GW150914 and GW151012 (not GW151226), the 0.1 Hz grid in all three. Hence the presence test.

## Model
`Re[ sum_k a_k exp(2 pi i (k * spacing + offset) t) ]` per comb. Each a_k is a fixed complex amplitude.
- A comb with sidebands is the same sum repeated at offset + m * sideband_spacing.
- With offset 0 the comb is a real periodic waveform g(t/P).
- With an offset it is g(t/P) times a carrier exp(2 pi i offset t).
- A comb with `track_phase` (v0.3; the L1 1.9464 Hz comb) has modulated timing and gain:
  `Re[ G(t) g((t - tau(t))/P) exp(2 pi i offset (t - tau(t))) ]` with `tau(t) = tau_p(phi(t)) + tau_s(t)`,
  `G(t) = g_p(phi(t))`, `phi(t) = frac(f_mod t)`.
  - `tau_p`, `g_p`: periodic tables over the modulation cycle (`n_phase` knots, linear interpolation). They replace
    the sideband combs.
  - `tau_s`: a slow delay, a linear spline with knots every `knot` s and a random-walk prior of rate `q` (s^2/s).
  - Across the protected window `tau_s` is in-painted by its prior (a straight line between the neighbouring
    knots) and the periodic part is predicted from the cycle.

The template is evaluated from a tabulated g (inverse FFT, oversampled 32x, linear interpolation), so it costs
O(n) per comb rather than O(n * teeth).

## Parameters
Settings:
- `combs` per detector: a list of candidate combs, each a dict with `name`, `spacing`, `offset`, optional
  `fmin`/`fmax` (fold only where the comb lives) and optional `sideband_spacing` + `sideband_orders`.
  The list is a prior: every comb is tested for presence in every segment. Defaults (GW150914 hour):
  - H1 `16Hz` (15-2000 Hz) and `8Hz-odd` (16 Hz spacing, +8 Hz offset; 15-2000 Hz);
  - L1 `1Hz+0.25` (0.999974419 Hz, +0.250694 Hz; 15-60 Hz), `1.9464Hz` (1.946428155 Hz; 15-60 Hz; tracked:
    `track_phase=dict(n_phase=32, q=1e-7, knot=4.0)`, modulation at its `sideband_spacing` 26.525 mHz, no
    sideband combs) and `0.1Hz-grid` (0.1 Hz; 15-2000 Hz).
  - `track_phase` (per comb; None, True or a dict overriding `track.DEFAULTS`): `mod_spacing` (Hz; default the
    comb's `sideband_spacing`), `n_phase` (32; 0 = no periodic part), `q` (1e-7 s^2/s; 0 = no slow delay),
    `knot` (4 s), `gain` (True: fit the periodic complex gain), `iters` (8), `tau_sd` (0.03 s, weak prior on the
    periodic delays), `halfwidth` (0.5 Hz: footprint around each tracked tooth, whose power the modulation
    spreads). `track_phase` and `sideband_orders` exclude each other (ValueError).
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
- `search` (v0.4; None = off, or a dict of settings, {} = defaults): the per-run comb search (`search.py`). Lines:
  the resonance census spectrum of the prepared data (64 s Blackman–Harris Welch over fully usable segments, 4 Hz
  floor, Bonferroni alpha 1e-3 over fmin–fmax minus `exclude` and the mains bands), local maxima ≥ 4 bins apart, the
  400 strongest, each refined on the hour (largest DFT bin, then a 1/(8T) sinc-interpolated zoom). Seeds: pairs of
  lines 0.5–40 Hz apart (12 nearest neighbours); each grows by alternating a least-squares (spacing, offset) fit to
  the matched lines and a re-match within 2 mHz over a tooth range that doubles. A candidate needs ≥ 5 matched lines
  filling ≥ 25 % of the teeth between its lowest and highest line (lattices like the 0.1 Hz grid string a few lines
  together at 0.6 Hz with < 2 % fill); candidates sharing half their lines with a better one are dropped; at most 8.
  Each is folded from its lowest line − one spacing to its highest + one spacing, snapped to the 1/T grid where that
  moves the highest tooth by < 0.1/T (FFT read-off instead of a chirp-z transform), with `select="significant"`
  (only teeth above the presence threshold), and passes the same presence test as a listed comb. With `combs={}`
  the search alone proposes candidates (the generic pipeline, with `exclude` = the violin regions). The search runs
  on the first pass only: later passes fold the same candidates (`CombState.searched`, read from `previous`), so the
  lines other components take later do not change which combs are tried. `occupied` claims every tooth of a present
  comb in its fold range (kept or not), so the resonance census exclusions do not flip with the tooth selection. On GW150914 it
  finds H1 16 Hz (59 teeth kept) and L1 0.999975 Hz + 0.2507 Hz (23) and 1.946429 Hz (17, untracked); on GW151226 H1
  1 Hz + 0.5 Hz (34) and 16 Hz (39) and L1 11.9849 Hz (10); on GW170104 nothing. Not found: the weak combs
  detected only by stacking (H1 8 Hz odd teeth) and the L1 0.1 Hz lattice; the tracked 1.9464 Hz comb is folded
  fixed (its timing track needs the listed comb's settings).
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
shrunk complex amplitudes, SNR^2 before shrinkage, the presence diagnostics (`present`, `n_allowed`,
`n_sig`, `n_null`, `stack_z`, `threshold`), and `track`: None for a fixed (or absent) comb, else a dict with
`f_mod`, `tau_p`, `g_p` (complex), `knot`, `tau_s` (961 knots on the hour) and diagnostics (`cost_fixed`,
`cost_tracked`, `sigma2`, `hist`, `peak`, `dof`, `penalty`). `track_path` records the path taken ("" for a comb
without `track_phase`, "fixed" when absent, "tracked", "rejected", "no-psd"), with `track_dcost` (cost_fixed -
cost_tracked) and `track_penalty`. Amplitudes stay in strain; the state pickles.

## Fitting method
1. Prepare the data:
   - zero the protected samples, before any filtering (they are replaced by zeros before anything else reads
     the data);
   - fade the usable samples next to them (raised cosine, 0.5 s);
   - taper the ends (2 s);
   - high-pass at 10 Hz. Without this step, the large low-frequency strain leaks through the gap into every tooth.
2. Only full-weight samples are used. The per-run search (v0.4) reads the same prepared data, through Welch
   segments with no unusable sample and the zeroed hour's DFT: a x1000 burst in the window leaves its candidates,
   the kept teeth and the template bit-identical (`tests/test_search.py`). `occupied(state)`: ±`footprint_halfwidth`
   around each kept tooth (the tracked comb: its halfwidth), for the resonance census.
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
9. Tracked comb. **Presence is tested on the fixed fold first** (steps 3-5, unchanged): the tracked fit runs only
   for a present comb; an absent tracked comb keeps no teeth and no track. A wandering comb loses coherence in a
   fixed fold, so the test is conservative for it (the 1.9464 Hz comb still passes easily on GW150914: 18
   significant teeth). Then, on all its allowed teeth:
   - data: the prepared data with the faded samples kept (not hard-zeroed: a hard edge at the end of each fade
     rings through any filter into the usable samples; the protected samples are zero in both, from before the
     high-pass), band-limited and decimated, whitened in [fmin - 3, fmax + 3] Hz (16 s Welch PSD of the used
     samples, 4 Hz running median, raised-cosine band edges), decimated to 128 Hz, unit variance;
   - fit on the used samples only, block coordinate descent, 8 iterations: a | (tau, G) per-tooth
     demodulation; g_p | (a, tau) linear least squares; (tau_p, tau_s) | (a, G) one Gauss-Newton step with step
     halving (sparse normal equations; priors: random walk on tau_s, weak ridge on tau_p, mean of tau_p pinned
     to 0); initialised by a fold over the modulation cycle (grid search of delay, then gain, per phase bin);
   - amplitudes de-whitened per tooth; SNR^2 against the fold's local noise (the gain is normalised to mean
     |G|^2 = 1); the shrinkage and the SNR^2 cut of step 6 as for a fixed comb;
   - leakage guard in the tracked frame (option (a) of the review): the local-peak test of step 7 is redone on the
     demodulated data, at w_k +- pi/T with the fitted tau and G (`track["peak"]`). The fixed fold's test must not be
     used: a wandering tooth decoheres there (on GW150914 the 27.25 Hz tooth has fixed-fold |a|^2 0.0 against 1.4
     and 0.8 half a bin away, but tracked SNR^2 86) and would be dropped;
   - acceptance: the track replaces the fixed fold only if it lowers the cost (whitened chi^2 plus priors) by more
     than `penalty` = dof + 3 sqrt(2 dof), with dof the effective number of track parameters (trace of the
     prior-regularised hat matrix of the delays, plus 2 n_phase - 2 for the periodic complex gain; ~145 for the
     defaults on a 256 s test segment, 324 on the GW150914 hour, where the drop is 8476 against a penalty of 401). Else the fixed fold stands (`track_path` =
     "rejected"). If the in-band noise spectrum cannot be estimated (fewer than 4 clean 16 s stretches), a warning
     is issued and the fixed fold stands (`track_path` = "no-psd").
   Fit ~10 s on the hour, template 0.5 s.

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
- L1 1 Hz + 0.25 Hz (36 kept), 1.9464 Hz (22, phase-tracked; 18 significant on the fixed fold), the grid (94) and the
  11.985 Hz comb on teeth 2 and 3 (23.970 and 35.955 Hz, both significant; at most 1 in a shifted copy). The
  census had this comb in GW151226 only; here it is weak (<= 2.2e-23).
- BNS range +0.17 % (H1, 71.86 -> 71.99 Mpc) and +0.55 % (L1, 61.06 -> 61.40 Mpc; +0.36 % with v0.2);
  sigma(36+36) +0.18 % / +0.55 %.
- L1 1.9464 Hz teeth with line ratio > 2: 17 -> 2 (v0.2: 17 -> 9); max ratio 8.3 -> 4.3. The track: slow delay
  rms 2.9 ms, periodic delay range 26.5 ms. The gain |g_p| is 0.43 at its lowest knot, but 0.14 interpolated
  between knots, where its phase jumps from -0.85 to +1.48 rad across the reset: the linear interpolation of a
  complex gain through a fast phase jump passes near zero, so the depth of the dip is partly a knot-resolution
  effect (see the caveat below).
- The 27.25 Hz tooth (k = 14) is also tooth 27 of the 1 Hz + 0.25 Hz comb (27.25000 Hz), which comes first in the
  catalogue and keeps it (SNR^2 66); the tracked comb fits the other 22.
- One-window prediction of the integrated v0.3 alone on the partial residual (64 windows, as in the table above):
  940 (23 teeth, research fitter 940; before the tracked-frame leakage guard 927 with 22).
- Fit about 14-15 s per pass for both detectors (on-grid combs read off one FFT; the tracked comb ~4-10 s; 80 s with
  chirp-z transforms).

Phase tracking of the L1 1.9464 Hz comb (docs/research/2026-12-24-comb-phase.md):
- the fold at the 37.70 s cycle (32 bins, one delay and complex gain each) explains the comb's time variation:
  chi2 2360 -> 764, noise expectation 736;
- the tracked model reproduces the measured asymmetric sidebands without sideband parameters (median
  |sb|/|main| over 18 strong teeth, data vs model): +1 0.59 vs 0.68, +2 0.47 vs 0.45, -1 0.21 vs 0.20,
  -2 0.14 vs 0.17; ratio vs tooth index r = 0.99 / 1.00 for +1 / +2;
- one-window prediction (64 held-out 5 s windows, whitened gain in their 4 s interiors):

  | Model | Predicted | In-sample | vs v0.2 (paired sd) |
  |---|---|---|---|
  | fixed waveform | 397 | 404 | -131 (31) |
  | v0.2, fixed + +-1, +-2 sidebands | 527 | 574 | 0 |
  | v0.2 as integrated (+1, +2, -1) | 525 | 564 | -2 (4) |
  | slow delay only | 554 | 771 | +26 (44) |
  | periodic delay + gain only | 548 | 577 | +21 (15) |
  | periodic delay (no gain) + slow | 895 | 1007 | +368 (45) |
  | **periodic + slow (v0.3 settings)** | **940** | 1056 | **+412 (43)**, better in 80 % of windows |

  q 3e-8 / 3e-7: -29 (9) / +12 (8); 16 or 64 knots: within +-9. The Laplace evidence prefers q ~ 1e-6, which
  predicts worse (the L1 15-60 Hz noise is non-Gaussian), so q is set by prediction;
- residual main teeth with 64 s line ratio > 2: 6 (v0.2) -> 2 (25.30 Hz, ratio 4.3, unchanged by any model: another
  line; 33.09 Hz 3.8 -> 2.3); sidebands with ratio > 2: 6 / 3 / 3 -> 1 / 1 / 1; L1 BNS range +0.17 % over v0.2;
- burst test (1e-17, hard edges, real data): state and template identical to the bit.

Caveats: one hour only (the comb is present in GW150914 only among three O1 hours), so the cycle's period, shape
and stability are known for this hour; `mod_spacing` is a setting, not fitted per segment. The physical origin
is unknown (one hypothesis: a timing source that drifts and resynchronises every 37.7 s). The gain dip at the
reset may partly be a knot-resolution effect (the delay moves ~25 ms within about one 1.2 s knot and the gain
phase by ~2.3 rad between neighbouring knots; the interpolated |G| reaches 0.14 against 0.43 at the knots; 64 knots
did not predict better). The cycle is coherent but evolves over the hour (a profile from three quarters explains
44-79 % of the fourth's excess); the slow track absorbs part of that.

Signal absorption near the protected window (measured in review): the tracked template absorbs ~1-1.2 % of the
power of an injected 20 -> 60 Hz chirp that ends at the fade edge, against 0.24 % for the fixed comb (the slow delay
and gain bend to follow it in the last knots before the window). The protected samples themselves never enter, and
for GW150914 this is irrelevant (the merger is inside the window, the comb template there is a prediction), but a
long in-band signal near the window is absorbed more by a tracked comb than by a fixed one.

Tests (`tests/test_model.py`, simulated white noise): recovery of teeth and a sideband with derived tolerances,
absent comb, sideband needs its parent, stacked weak comb, a lone line on one tooth does not make a comb present
(5 seeds), FFT fold = direct DFT (to float64 rounding), decimated = exact, leakage guard, near-coincident teeth,
lattice selection, footprint, the default catalogue, a save/load round trip through the driver, and the
protected-window test: a hard-edged
x1000 burst filling the window leaves every array of the state and the template identical to the bit
(seeds 0, 1, 2). `tests/test_track.py` (a simulated comb with a 16 s delay cycle and a slow wander; thresholds
derived from the parameter count and the Cramer-Rao delay error): tracked waveform and delay recovery, the
fixed comb's loss matches the decoherence predicted from the truth, an absent tracked comb has no teeth and no
track, prediction inside a protected window, the burst test through the tracked path (every state array, the
track included, and the template identical to the bit, seeds 0-2), each part alone is worse, a save/load round
trip through the driver, settings and footprint; and (review fixes) a tooth that decoheres on the fixed fold is
kept by the tracked-frame leakage guard, the guard still drops a tooth next to a stronger off-tooth line, a comb
without wander keeps the fixed fold (track rejected, identical template), and too little clean data falls back to
the fixed fold with a warning.

Version history:
- 0.1-0.2: presence-tested exact epoch fold (FFT on the 1/T grid, chirp-z off it), lattice grid, leakage guard,
  `min_separation`; the 1.9464 Hz comb with sideband combs +1, +2, -1.
- 0.3: `track_phase`: the 1.9464 Hz comb as one waveform with a periodic (37.70 s) delay and gain and a slow
  random-walk delay, replacing its sideband combs; `_prepare(zero=False)`; per-comb footprint half-width.
  Review fixes: leakage guard in the tracked frame, acceptance penalty, no-PSD fallback, `track_path` diagnostics.

Open items:
- The leakage guard also drops weak real teeth: in a synthetic SNR^2 ~ 3 regime it keeps 38 % of the true teeth
  against 57 % without it, and the template MSE is ~12 % worse. That is conservative (it removes less), but the
  cross-validation gains above predate the guard and were not re-measured with it.

## References
- GWOSC O1 instrumental line lists (8 Hz OMC-dither comb, 22.7/25.6 Hz combination lines, 0.99997 Hz and
  1.9464 Hz combs).
- docs/research/2026-12-23-residual-lines.md.
