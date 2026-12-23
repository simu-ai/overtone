# A phase-tracked comb for the L1 1.9464 Hz comb (follow-up to the comb study)

Status: research note, complete. Nothing in `src/` was changed and nothing was committed. The proposed component
change is `docs/research/combs-phase/code/comb-track-v0.3.patch` (comb v0.2 → v0.3: new `track.py`, hooks in
`model.py`, `MODEL.md`, 6 new tests). It is made against the committed comb v0.2 (`69789ad`). It applies cleanly
there (`git apply --check` on a copy of that tree). It does **not** apply to the working tree on
`feature/comb-model`, which the integration agent was refactoring while I worked (`_Decimator` → `_Transform`).
All 19 comb tests and the 73 repository tests pass with the patch.

## Question and answer
The L1 1.9464 Hz comb (spacing 1.946428155 Hz, 15–60 Hz) was the only comb that the fixed-waveform model v0.2
removed only partly. Six main teeth kept a 64 s line ratio above 2, and it had asymmetric sidebands at
±26.525 mHz. Can one waveform with a tracked delay τ(t) remove it, signal-safely and predictively?

**Yes, but the delay is mostly a periodic 37.70 s cycle, not a random walk.** The model that works is:

> m(t) = Re[ G(t) · g((t − τ(t))/P) ], τ(t) = τ_p(φ(t)) + τ_s(t), G(t) = g_p(φ(t)), φ = frac(t · 26.525 mHz)

Its parts:
- τ_p and g_p are periodic tables over the 37.70 s cycle (32 knots);
- τ_s is a slow random-walk delay (knots every 4 s, rate q = 1e-7 s²/s).

In the one-window prediction test (64 held-out 5 s windows), this model predicts a whitened gain of **940**,
against **527** for v0.2 with sidebands and **397** for the fixed comb. The paired difference to v0.2 is
**+412 ± 43** (9.7 sd), and the tracked model is better in 80 % of the windows. It also reproduces the measured
asymmetric sidebands with no sideband parameters.

## Data and method
- Input: the comb study's L1 residual (raw − calibration − signal − mains v1.2, `combs/code/scripts/s0_base.py`
  caches). From it I subtract the v0.2 template of the *other* L1 combs (1 Hz + 0.25 Hz, 0.1 Hz grid), which leaves
  the partial residual this comb sees.
- Preparation, as in the comb component:
  - zero the protected window (−4…+1 s);
  - 0.5 s fades, 2 s end tapers, 10 Hz high-pass;
  - whiten with the comb study's 16 s continuum;
  - band-limit and decimate to 256 Hz.
  Gains are whitened full-rate units, as in the comb report.
- Teeth k = 8…30 (15.6–58.4 Hz), on whitened data, so the common delay weights each tooth by its SNR.
- The research fitter is `code/ptc.py`. It uses block coordinate descent on the used samples:
  - a_k | (τ, G): demodulation;
  - g_p: linear least squares;
  - (τ_p, τ_s): a Gauss–Newton step on sparse normal equations, with priors (a random walk on τ_s, a weak ridge on
    τ_p, and the mean of τ_p pinned to 0) and step halving.
  It is initialised by folding the data at the 37.70 s cycle and grid-searching the delay and gain per phase bin.
- Honest arbiter: the comb report's one-window prediction test, with the comb study's seed (`m6_inwin.py`).
  - Each fit gets one extra 5 s protected window plus fades.
  - The gain is measured in the window's 4 s interior.
  - I raised the number of windows from 16 to 64, because the comb is weak (about 15 whitened units per 4 s).
  - Paired sd: 2·sqrt(σ²·|m₁ − m₂|²) over the interiors.

## 1. What τ(t) looks like (fig1, fig2)
- **Per-block delays** (`m1_blocks.py`, grid search of one common delay per block, fixed waveform):
  - In 240 s blocks the delay explains almost all of the blocks' excess: χ² 1351 → 442, against a noise
    expectation of 368. This is the comb report's "common phase".
  - In 4–8 s blocks the delays oscillate. Their periodogram peaks exactly at the sideband frequency: 2.8–3.1 ms
    at 26.50 mHz (8 s blocks: 3.06 ms at 26.47 mHz). A second harmonic of 1.9 ms sits at 53 mHz. Over the scan,
    the median amplitude is 0.47 ms and the 99th percentile 1.45 ms.
- **Fold at the 37.70 s cycle** (`m2_modfold.py`, 32 phase bins, one delay and complex gain per bin):
  - χ² drops from 2360 to 764. The noise expectation is 736, and the fit uses 96 more parameters. One delay and
    gain per phase of the cycle therefore explains the comb's whole time variation at this resolution.
  - Shape (fig2, fitted τ_p): over about 28 s the delay drifts slowly from +3 to −2 ms. It then falls faster, to
    −12 ms in about 5 s, jumps to +14 ms within about 1.2 s, and relaxes to +4 ms in about 3 s. The gain stays
    near 1 and drops to about 0.45 around the jump.
  - In short, it is a slow drift and a fast reset every 37.70 s, close to a sawtooth.
- **Why the sidebands are asymmetric and grow with frequency.** A phase ramp of ω_k·τ(t) moves power to one side,
  as single-sideband modulation does, and the ramp grows with k. The fitted model's own sidebands
  (`m10_sidebands.py`, 18 strong teeth) match the measured ones:

  | Sideband | Median \|sb\|/\|main\|, data | Model | Correlation across teeth (data vs model) | Model ratio vs k |
  |---|---|---|---|---|
  | +1 | 0.59 | 0.68 | 0.77 | r = 0.99 |
  | +2 | 0.47 | 0.45 | 0.92 | r = 1.00 |
  | −1 | 0.21 | 0.20 | 0.58 | — |
  | −2 | 0.14 | 0.17 | 0.40 | — |

  The FM picture in the comb report was right. The modulation is not sinusoidal FM but a periodic sawtooth-like
  delay.
- **Stability of the cycle** (`m8b_quarters.py`, leave one quarter out): the cycle profile taken from the other
  three quarters explains 77 / 64 / 44 / 79 % of each quarter's excess χ². The cycle is coherent over the hour
  but evolves somewhat, which is what the slow track τ_s absorbs.
- **Slow wander τ_s** (fig1a): rms 3.0 ms, range −6.6…+8.5 ms over the hour. It agrees with the 64 s block delays.
- **The 37.7 s cycle is not locked to the comb**: 37.70 s is 73.38 comb periods. The fitted modulation frequency
  is flat over 26.50–26.56 mHz (`m3_modscan.py`), so I kept the comb study's 26.525 mHz.

## 2. Model comparison: one-window prediction, 64 windows (fig3)
`m12_table.py`. Gains are whitened, summed over 64 × 4 s.

| Model | Predicted gain | Full-data fit (in-sample) | vs v0.2 (paired sd) | Windows better than v0.2 |
|---|---|---|---|---|
| fixed waveform, no sidebands | 396.6 | 404.1 | −130.7 (31.0) | 33 % |
| **v0.2: fixed + ±1, ±2 sidebands** (comb report) | 527.3 | 574.1 | 0 | — |
| v0.2 integrated (+1, +2, −1 sidebands) | 525.0 | 564.1 | −2.2 (3.9) | 23 % |
| slow delay only (q 1e-7) | 553.5 | 771.2 | +26.2 (43.9) | 59 % |
| periodic delay + gain only | 548.1 | 577.3 | +20.8 (14.9) | 55 % |
| periodic delay (no gain) + slow | 895.1 | 1007.0 | +367.8 (44.5) | 78 % |
| periodic delay + gain + slow, q 3e-8 | 910.6 | 1000.0 | +383.4 (39.3) | 83 % |
| **periodic delay + gain + slow, q 1e-7, 32 knots** | **939.6** | 1055.7 | **+412.3 (42.7)** | 80 % |
| same, q 3e-7 | 951.7 | 1103.6 | +424.4 (46.0) | 80 % |
| same, 16 knots | 948.0 | 1057.5 | +420.7 (41.7) | 83 % |
| same, 64 knots | 946.0 | 1076.5 | +418.7 (43.0) | 81 % |
| **proposed component (patch, v0.3)** | **940.3** | 1057.7 | **+413.0 (42.8)** | 80 % |

- **The two parts need each other.** Alone, each predicts about as much as v0.2: slow delay +26 ± 44, periodic
  part +21 ± 15. Together they predict +412 ± 43. The periodic cycle only lines up once the slow wander is
  removed. A slow track by itself overfits (predicted/in-sample 0.72) and cannot predict the 37.7 s resets across
  a 6 s gap.
- **The periodic gain matters.** Without it the prediction is −45 ± 15 lower (895 vs 940).
- **Hyperparameters are not critical.**
  - q = 3e-8 / 1e-7 / 3e-7: 911 / 940 / 952; differences −29 ± 9 and +12 ± 8.
  - 16, 32 and 64 knots: within ±9.
  - A slow-knot spacing of 8 s was started but not finished.
  - The Laplace evidence (`m5_ml.py`) prefers a faster walk, peaking at q ≈ 1e-6 to 3e-6. At q = 1e-6, though,
    the held-out gain is lower (16 windows: 218 vs 241 for q = 1e-7) and the in-sample gain overfits (286 vs 218).
    The L1 band is non-Gaussian, so the evidence over-rewards flexibility. I recommend q = 1e-7 (prediction
    chooses, not ML).
- **Predicted / full-data ratio.** It is 0.89 for the tracked model, against 0.92 for v0.2 and 0.98 for the fixed
  comb. The tracked model gives up a little more in-sample gain, but it is far ahead on held-out gain.

## 3. Residual teeth, sensitivity, signal safety
`m7_ratios.py`, full-data fits, L1.

| Model | Main teeth with 64 s ratio > 2 | +1 / +2 / −1 sidebands with ratio > 2 | σ(36+36) vs v0.2 | BNS range |
|---|---|---|---|---|
| no 1.9464 Hz model | 17 | 15 / 10 / 11 | — | — |
| v0.2 (fixed + ±1, ±2) | 6 | 6 / 3 / 3 | 0 | 61.281 Mpc |
| fixed, no sidebands | 11 | 12 / 10 / 4 | −0.066 % | 61.241 |
| periodic only | 8 | 7 / 3 / 3 | −0.006 % | 61.277 |
| slow only | 3 | 10 / 7 / 1 | +0.041 % | 61.307 |
| **tracked (periodic + slow)** | **2** | **1 / 1 / 1** | **+0.168 %** | **61.386 (+0.17 %)** |
| proposed component | 2 | 1 / 1 / 1 | +0.172 % | 61.389 (+0.18 %) |

- **Remaining teeth.** Six main teeth above ratio 2 become two:
  - 25.30 Hz (ratio 4.3), unchanged by every model, so another line at that frequency (not checked);
  - 33.09 Hz (3.8 → 2.3).
- **Hour-resolution residual.** Above the Bonferroni threshold (SNR² > 11.2), the tracked model leaves 0 sideband
  teeth and 1 main tooth (stacked Σ(SNR²−1) = 62). v0.2 leaves 0 by construction: it fits each of those exact
  frequencies, so this metric is in-sample and does not separate the models (fig4).
- **Sensitivity.** BNS range +0.17 % on top of v0.2's L1 comb gain (61.057 → 61.281 Mpc for all L1 combs, now
  61.386). The comb is weak, so its effect on sensitivity is small. The large relative gain in §2 is in a small
  absolute power.
- **Signal safety** (`m9_burst.py`, 1e-17 hard-edged burst at −3…+0.5 s):
  - the prepared data are identical to the bit;
  - the fitted state (a, τ_p, g_p, τ_s) is identical to the bit;
  - the maximum template difference is 0.0.
  The component has the same test on simulated data (2 seeds).
- **Across the protected window.** τ_s is a straight line between the neighbouring knots, and τ_p is predicted
  from the cycle. The last fast reset before the merger is at about −7 s, just outside the window, and the next
  at about +31 s (fig1b). No reset falls inside the protected window.

## 4. Proposed component change (comb v0.3)
Patch: `docs/research/combs-phase/code/comb-track-v0.3.patch`, against `src/overtone/models/comb/` at
`69789ad`. The working tree's own changes would need a manual rebase: in `fit`, the hook needs the band-limited
copy of the faded data and the per-comb `lo`, `hi`, `ok` and tooth frequencies.

- **Settings, per comb:** `track_phase` is None, True, or a dict overriding `track.DEFAULTS`:

  | Key | Default | Meaning |
  |---|---|---|
  | `mod_spacing` | the comb's `sideband_spacing` | modulation frequency |
  | `n_phase` | 32 | knots of the periodic tables (0: no periodic part) |
  | `q` | 1e-7 | random-walk rate of τ_s, s²/s (0: no slow track) |
  | `knot` | 4 | knot spacing of τ_s, s |
  | `gain` | True | fit the periodic complex gain g_p |
  | `iters` | 8 | iterations |
  | `tau_sd` | 0.03 s | weak prior on the periodic delays |
  | `halfwidth` | 0.5 Hz | footprint half-width around each tooth |

  `track_phase` and `sideband_orders` exclude each other (ValueError). The L1 default becomes
  `dict(name="1.9464Hz", spacing=1.946428155, fmax=60, sideband_spacing=0.026525,
  track_phase=dict(n_phase=32, q=1e-7, knot=4.0))`, with no sideband combs.
- **State:** `CombFit.track` is None for a fixed comb. For a tracked comb it is a dict:
  - the fitted tables: `f_mod`, `tau_p` (n_phase), `g_p` (n_phase, complex), `knot`, `tau_s` (one knot per
    4 s: 961 on the hour);
  - diagnostics: `cost_fixed`, `cost_tracked`, `sigma2`, `hist`.

  The amplitudes stay in `amp`, as strain (de-whitened per tooth), so the state is self-contained and pickles.
- **Fit**, only when the comb is present: the presence test is unchanged and uses the fixed fold.
  1. Whiten the faded (not hard-zeroed) prepared data in [lo − 3, hi + 3] Hz: 16 s Welch, 4 Hz running median,
     raised-cosine band edges. Then decimate to 128 Hz.
  2. Run the fitter above (`track.fit`) on all allowed teeth.
  3. Compute SNR² against the fixed fold's local noise, then apply the usual shrinkage and SNR² > 1 cut.
  Fit time is about 12 s on the hour.

  Two lessons from building it:
  - **Whiten the faded data, not the zeroed data.** The component's zeroed data have a hard step at the end of
    each fade. Filtering that step rang into the usable samples and spoiled the predictions next to gaps: the
    first version predicted 724 instead of 940.
  - **Per-period block sums were tried and rejected.** A variant on per-tooth sums over one comb period is about
    5× faster, but it was 3.5× less accurate on simulated data (template error 2.4 % vs 0.7 %).
- **Template:** G(t) · g((t − τ(t))/P) from the same oversampled table, still O(n). It takes 0.6 s.
- **Footprint:** ±0.5 Hz around each tracked tooth, because the resets spread the teeth (instead of ±0.05 Hz).
- **Agreement with the research fitter on the hour:**
  - in-sample gain 15117 vs 15044;
  - template difference 2 vs 14957 (whitened power);
  - held-out prediction 940.3 vs 939.6.
- **Tests (`tests/test_track.py`, simulated white noise).** The simulated comb has a 16 s cycle with a 2 s dip to
  −8 ms and a 2 ms slow wander.
  - The tracked template error is below 2 % (measured 0.7 %); the fixed comb's is above 25 %. The delay is
    recovered to below 1 ms rms (0.5 ms).
  - Inside a 5 s protected window the template error is below 2 % (measured 0.5 %).
  - Burst test: state and template identical to the bit (2 seeds).
  - Each part alone is worse than both together: slow only 18 %, periodic only 11 %.
  - Settings validation and footprint.

  Existing tests changed: the version is now 0.3, and the default catalogue expects `track_phase` instead of the
  sidebands.

## Not established / caveats
- **One hour, one comb.**
  - The 1.9464 Hz comb is only present in GW150914 among the three O1 hours checked, so the cycle's
    period, shape and stability are known for this hour only.
  - The modulation frequency is a setting, the comb study's 26.525 mHz; it is not fitted per segment. A
    different hour could need it refitted. A scan, like `m3_modscan.py`, could be added to the fit.
- **Physical origin unknown.** One hypothesis is a timing source that slowly drifts and resynchronises every
  37.7 s. Nothing here tests it.
- **The ML criterion picks a much faster walk than prediction.** This is evidence that the L1 15–60 Hz noise is
  non-Gaussian. q is set from the held-out windows of this hour.
- **The gain dip at the reset (|g| ≈ 0.45)** may be partly a resolution effect: the delay changes by about 25 ms
  within about one knot (1.2 s). 64 knots did not do better (+6 ± 7).
- **The 25.30 Hz residual (ratio 4.3)** is not this comb's. Not investigated.
- **Spacing.** The block-phase fit gives 1.946428177 Hz; the default setting is 1.946428155 Hz. Either gives the
  same tracked fit (in-sample gain 15044 for both, `m11_spacing.py`), because the slow track absorbs a frequency
  error.

## Files
- **Code** (`docs/research/combs-phase/code/`):
  - helpers: `pc.py` (data and whitening), `ptc.py` (research fitter);
  - `p0_data.py`: caches;
  - `m1_blocks.py`: block delays;
  - `m2_modfold.py`, `m3_modscan.py`: the 37.7 s fold and the modulation-frequency scan;
  - `m5_ml.py`, `m5b_ml.py`: evidence for q;
  - `m6_inwin.py`: prediction test, `NW=64`; the `comp:` spec needs `PYTHONPATH=<patched src>`;
  - `m7_ratios.py`: teeth, ratios, σ, BNS;
  - `m8_quarters.py`, `m8b_quarters.py`: stability;
  - `m9_burst.py`: burst test;
  - `m10_sidebands.py`: sideband reproduction;
  - `m11_spacing.py`: spacing check;
  - `m12_table.py`: table;
  - `c1_comp.py`: component vs research fitter;
  - `figs.py`: figures.
- **Logs:** `code/logs/`.
- **Patch:** `code/comb-track-v0.3.patch`.
- **Figures** (`docs/research/combs-phase/`):
  - `fig1_tau_track.png`: the slow delay over the hour, and the full τ(t) around the merger;
  - `fig2_cycle.png`: periodic delay and gain over the 37.70 s cycle;
  - `fig3_prediction.png`: one-window prediction test;
  - `fig4_teeth.png`: two teeth at hour resolution, before and after.
- **Scratch caches:** `/private/tmp/claude-501/s/888114121113/scratchpad/combs-phase/` (data, windows, states,
  templates, and the patched source copy `work/`).
