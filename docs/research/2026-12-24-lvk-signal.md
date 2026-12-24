# The LVK posterior sample as the pipeline's signal, and the posterior-marginalised leftover (lvk-signal), 2026-12-24

Follow-up of the quick look `docs/research/2026-12-24-lvktemplate.md` (the conventions, the 2020 waveform flags,
the calibration spline and the linearity shortcut are validated there). Branch `feature/lvk-signal`.

## What was built

- **`src/overtone/models/external_signal/`** (v1.0, MODEL.md, tests). A signal component (kind "signal") that
  subtracts the H1/L1 strain of one GWTC-2.1 posterior sample (default the max-L sample; option `sample=<row>`).
  - Waveform: IMRPhenomXPHM with the release's legacy flags (PrecVersion 223, HM 122019, FinalSpinMod 3), from 15 Hz.
  - The sample's calibration spline is applied. The strain is zero outside the protected window: < 0.1 % of its
    energy falls outside it (0.1 % for GW151226, whose window starts at −12.1 s).
  - **One common amplitude refit**, A = Σᵢ Re⟨dᵢ,hᵢ⟩ / Σᵢ⟨hᵢ,hᵢ⟩ over H1 and L1. The max-L sample's distance is a
    conditional draw. Nothing else is fitted.
  - The PE files are fetched from Zenodo 6513631 into `data/pe/` (gitignored) and cached. The release, file, label
    and sample row are recorded in the state (`provenance`). The event → PE file id mapping is
    `overtone.data.PE_FILES`.
- **Pipeline** (`overtone.pipeline`). `signal_choice`: the generic configuration uses `external_signal` for every
  event with a PE file and falls back to our search (signal v1.3) otherwise. `scripts/run_event.py --signal
  auto|lvk|ours` sets it. The summary gains `signal_model`, `signal_provenance`, `signal_amplitude`,
  `signal_removed` and `template_comparison`. The comparison runs our search on the same cleaned data and reports
  the match and difference SNR per detector, and the signal power removed by each template (ρ²) with their gap.
- **`posterior_leftover(dec, n=100)`**. The leftover check marginalised over N posterior draws (seeded) by the
  linearity shortcut. It returns the distribution of p per detector and for the network, and the posterior-averaged
  ρ² against its off-source null. `combine_leftover` combines events: the stacked standardised mean against a
  Monte Carlo null (the lowbump `stacked()` idea), and Fisher. `run_event.py --posterior N` writes
  `<run>_leftover_posterior.npz` (the per-draw rows and the null array).

## Checks

**Shortcut vs full `leftover()`** (`lvk-signal/code/validate_posterior.py`, GW190521, three draws):

| draw | ρ² shortcut / full | \|z\| H1 | \|z\| L1 | network p | L1 p |
|---|---|---|---|---|---|
| 16726 | 16.72 / 16.52 | 2.711 / 2.707 | 3.409 / 3.382 | 0.039 / 0.042 | 0.042 / 0.045 |
| 289 | 8.25 / 8.26 | 2.455 / 2.468 | 2.311 / 2.284 | 0.50 / 0.50 | 0.44 / 0.45 |
| 23769 | 14.27 / 14.23 | 2.059 / 2.102 | 3.749 / 3.745 | 0.085 / 0.086 | 0.017 / 0.017 |

The synthetic test (`tests/test_pipeline_leftover.py`) checks the same within 2 %. 100 draws take ~15 min per event
with two runs in parallel.

**Do the noise models see the protected window? No, but our own template leaks out of it.**
(`lvk-signal/code/protected_blind.py` on GW151226; `noise_identity.py`.)
- Every noise component was refitted for one pass from its run state: (a) on the run's partial data; (b) again;
  (c) with a different signal inside the protected window (our v1.3 template minus the LVK one).
- (a) = (b) = (c) **bit for bit** for response, mains, calibration, comb and resonance, in H1 and L1. The fits
  are deterministic and blind to the protected window.
- The full runs are nevertheless **not** bit-identical between the two signal choices: GW151226 −lvk against
  −generic-spin, and GW150914 likewise (see the table under "Results"). The cause is our v1.3 template, not the
  noise models. It is non-zero on all 192 018 samples of its data window outside the protected window, at ≤ 4.9e-27
  (1.2e-5 of its peak). That is ringing from the frequency-domain time shift of a template with a sharp 20 Hz
  onset. The noise fits see this leak. The LVK template is exactly zero there.

| run pair | mains | calibration | comb | resonance (max \|Δ\|/max, H1 / L1) |
|---|---|---|---|---|
| GW151226 | 1.3e-9 / 3.4e-9 | 2.6e-10 / 7.8e-11 | 5.8e-8 / 4.1e-11 | 1.2e-4 / 3.4e-4 |
| GW150914 | 3.5e-7 / 3.9e-9 | 3.8e-8 / 1.2e-9 | 5.7e-6 / 3.9e-8 | 8.5e-3 / 3.3e-5 |

The resonance census amplifies these differences. Its discrete line choices react to 1e-6 input changes. On
GW150914 −lvk the resonance's pass-to-pass change stays at 1.5–2.5e-3 (tol 1e-3), so the run stops unconverged at
4 passes. The −generic-spin run converged in 3 passes. This is a property of the census, not of the signal choice.
Fix (recommended, not done here): zero our v1.3 template outside the protected window, as `external_signal` does.

## Results (five events, `<EVENT>-lvk` runs)

Runs: `scripts/run_event.py <EVENT> --tag=-lvk --posterior 100` (generic configuration, signal = LVK max-L, two at
a time). **Where the numbers come from.**
- Every number in this table comes from a **full pipeline run** (`<EVENT>-lvk`). The "ours" columns are our search
  refitted on that run's cleaned data inside its summary.
- The t_peak fix (commit 721b1ff) was applied to the saved runs without a refit (`fix_tpeak.py`). GW151226 and
  GW190521, whose t_peak moved by 1–4 ms, were then re-summarised (`--summary-only`). The other three moved by
  ≤ 0.12 ms and keep their earlier summaries.
- **Signal-only swaps** (the generic-spin run's noise fits, only the signal replaced; valid because the noise fits
  are blind to the protected window, see above): the GW170814 Q-scan and the GW190521 shortcut validation.

| event | LVK SNR H1 / L1 / net (A) | ours H1 / L1 / net | match H1 / L1 | removed ours → LVK (gap) | leftover ρ² (p) ours (generic-spin) → LVK | posterior ρ² median [10–90 %] (null median / q99) | net p median (share < 0.05) | H1 p median (share) | L1 p median (share) | passes |
|---|---|---|---|---|---|---|---|---|---|---|
| GW150914 | 20.52 / 13.93 / 24.80 (1.060) | 20.47 / 13.90 / 24.75 | 0.994 / 0.991 | 603.7 → 610.1 (+6.4) | 9.8 (0.93) → 10.0 (0.93) | 11.1 [7.9, 16.5] (14.8 / 27.8) | 0.85 (0.00) | 0.59 (0.00) | 0.92 (0.00) | 4 (not conv.) |
| GW151226 | 10.80 / 8.69 / 13.86 (1.042) | 10.69 / 8.05 / 13.38 | 0.970 / 0.959 | 174.2 → 189.7 (+15.5) | 19.5 (0.50) → 20.2 (0.44) | 21.8 [21.0, 22.6] (19.5 / 32.3) | 0.30 (0.00) | 0.91 (0.00) | 0.35 (0.00) | 3 |
| GW170104 | 9.58 / 10.49 / 14.20 (1.059) | 9.59 / 10.18 / 13.98 | 0.983 / 0.979 | 193.2 → 199.8 (+6.6) | 13.4 (0.73) → 10.0 (0.95) | 12.9 [10.9, 16.9] (15.4 / 28.5) | 0.75 (0.00) | 0.69 (0.00) | 0.78 (0.00) | 3 |
| GW170814 | 9.74 / 14.24 / 17.25 (1.056) | 9.47 / 14.11 / 17.00 | 0.990 / 0.991 | 289.0 → 295.6 (+6.7) | 19.2 (0.18) → 12.2 (0.76) | 15.6 [12.8, 18.4] (14.8 / 27.9) | 0.42 (0.04) | 0.06 (0.44) | 0.48 (0.03) | 3 |
| GW190521 | 8.76 / 12.88 / 15.57 (1.088) | 8.72 / 11.92 / 14.77 | 0.934 / 0.918 | 217.4 → 240.7 (+23.3) | 15.2 (0.08) → 5.3 (0.85) | 13.0 [6.6, 19.8] (8.3 / 20.6) | 0.13 (0.30) | 0.59 (0.02) | 0.05 (0.53) | 4 |

Notes on the columns:
- "LVK SNR" is ⟨h,d⟩/|h| at the sample's own time and phase (no maximisation). A is the common amplitude.
- "removed" is Σ 2⟨d,h⟩ − ⟨h,h⟩ on the run's signal PSD.
- The leftover of the −lvk run uses the template family about the LVK sample (its detector-frame masses and
  χ_eff). The generic-spin run's family is about our own fit.
- With the LVK template the H1 − L1 merger-time difference is the sample's sky delay: +7.05, +1.10, −2.95, +8.28,
  +1.19 ms.
- Leftover per detector with the LVK template, |z| (p): GW150914 H1 2.91 (0.63), L1 2.41 (0.92); GW151226 2.93
  (0.94), 3.61 (0.46); GW170104 2.84 (0.71), 2.47 (0.93); GW170814 **3.57 (0.15)**, 2.69 (0.82); GW190521 1.98 (0.66),
  1.69 (0.83).

Figure: `lvk-signal/posterior_p.png` shows the leftover p of each of the 100 draws and the run's max-L value.

**Cross-event combination** (`combine_leftover`, `lvk-signal/combined.json`). Per event, the posterior-averaged
network ρ² is standardised by its off-source null (median, IQR-σ). The standardised values z, with p against the
null: GW150914 −0.79 (0.82), GW151226 +0.56 (0.30), GW170104 −0.42 (0.68), GW170814 +0.26 (0.40), GW190521
+1.48 (0.11).
- **Stacked mean +0.22, Monte Carlo p 0.41** (null: one off-source window per event).
- **Fisher p 0.46.**

There is no leftover signal at the merger across the five events. Caveat: the null of the averaged statistic is
the max-L residual off-source. Subtracting a posterior draw instead of the truth leaves h_true − h_k, which adds a
little on-source power even with a perfect model; the posterior medians sit 1–5 ρ² above the max-L values. So the
averaged statistic leans towards an excess, and its p-values are not conservative. Even so, nothing shows up.

## GW170814 H1: time–frequency look at the merger

Full band, whitened by the residual's own PSD (4 s median Welch outside the protected window), no band-pass.
Method (`lvk-signal/code/qscan.py`):
- Q-transform (gwpy, Q 4–64, 15–1024 Hz, 200 log-spaced rows), tile energy normalised by the per-frequency median
  over a 64 s chunk.
- Statistic: the loudest tile in [−0.5, +0.2] s about the merger, over the full band and again below 300 Hz (where
  a leftover would live).
- Null: the same statistic at 300 off-source times. Same run noise fits, both templates.

| | loudest tile (t, f) | p | loudest < 300 Hz (t, f) | p |
|---|---|---|---|---|
| H1 known noise removed | 27.6 (−2 ms, 162 Hz) | 0.003 | the same | 0.003 |
| H1 residual, ours | 12.5 (−356 ms, 961 Hz) | 0.50 | 10.0 (−162 ms, 258 Hz) | 0.69 |
| H1 residual, LVK | 12.5 (−356 ms, 961 Hz) | 0.50 | 10.0 (−162 ms, 258 Hz) | 0.69 |
| L1 known noise removed | 52.3 (−20 ms, 97 Hz) | 0.003 | the same | 0.003 |
| L1 residual, ours | 9.3 (−12 ms, 326 Hz) | 0.99 | 9.3 (+178 ms, 247 Hz) | 0.85 |
| L1 residual, LVK | 9.3 (+178 ms, 247 Hz) | 0.99 | 9.3 (+178 ms, 247 Hz) | 0.85 |

Off-source quantiles of the statistic (median / 90 % / 99 %): H1 12.4 / 15.9 / 18.7 (< 300 Hz: 10.8 / 14.3 / 17.5);
L1 12.6 / 15.7 / 20.9. Figure: `lvk-signal/GW170814_qscan.png`.

**No localized feature.** The H1 residual at the merger is unremarkable with either template. Its loudest tiles sit
at the off-source median and are 160–360 ms before the merger, at 260 and 960 Hz, away from the chirp track. They
are identical for both templates, so they are noise. The two templates differ by a difference-waveform SNR of
1.8–2.5. Nothing in the map points to a glitch, a higher mode or a calibration feature.

The marginal H1 matched-filter leftover (|z| 3.6–4.0) is therefore a coherent, template-shaped excess of ~3.5σ. It
is spread along the whole chirp, about z²/2 ≈ 7 in energy over many tiles, too weak to stand out as a tile. That is
what a modest noise fluctuation on the chirp track looks like. A glitch would make one loud tile. Not checked: the
GWOSC/Gravity Spy glitch list for H1 at 1186741861 (no generic web lookup was made).

## What it shows

- **The LVK template is the better default and costs nothing at run time.** The signal component takes 2–3 s per
  run against 150–260 s for our search.
  - It removes more signal power in every event: +6.4, +15.5, +6.6, +6.7 and +23.3 ρ².
  - It matches ours to ≥ 0.98 for GW150914, GW170104 and GW170814. For GW151226 (0.96–0.97) and GW190521
    (0.92–0.93) our aligned-spin template misses the mass ratio and precession.
  - A = 1.04–1.09, as in the quick look.
- **The noise fits are blind to the protected window, bit for bit.** The full −lvk and −generic-spin runs still
  differ slightly, because our v1.3 template leaks 1e-5 of its peak outside the window. The resonance census
  amplifies that up to 1e-2 (GW150914 H1). That run also stopped unconverged at 4 passes (resonance change
  2.5e-3 > tol).
- **The per-event leftover is unremarkable with the LVK template.**
  - The max-L network p is 0.44–0.95.
  - GW190521 L1 (p 0.02 with our template) is 1.69 (p 0.83) with LVK's: a template artefact, as the quick look
    found.
  - GW170814 network p moves from 0.18 to 0.76.
- **The posterior spread is the dominant uncertainty.**
  - GW190521: 30 % of the draws give a network p < 0.05 and 53 % an L1 p < 0.05, against p 0.85 at the max-L.
  - GW170814 H1: 44 % of the draws give p < 0.05 (median p 0.06, median |z| 3.93).
  - Both are expected from the h_true − h_k bias above, which is largest where the posterior is wide (GW190521)
    or the detector is weak. They are not evidence of a deviation.
- **GW170814 H1: no localized feature.** The Q-scan finds nothing at the merger with either template; the leftover
  is a diffuse ~3.6σ along the chirp.
- **Across events: stacked p 0.41, Fisher p 0.46.**
- **Fixed during this work.** Per-detector peak picking put GW151226's H1 merger time one cycle early. The merger
  time now follows from the sample's sky delay plus one common offset (721b1ff).

**What still fails / open.**
- GW150914 −lvk does not converge (resonance census oscillation at 2e-3). This is not caused by the signal.
- Our v1.3 template leaks outside the protected window. The fix, a mask, is recommended but not done.
- The posterior-averaged leftover has no proper null for the h_true − h_k term. That needs injections of posterior
  draws into off-source data.
- No glitch-list check for GW170814 H1.
- GW190412 has a PE file id in the registry but has not been run.

## Files

`src/overtone/models/external_signal/` (model, `pe.py` loader, `waveform.py`, MODEL.md, tests);
`overtone.pipeline` (`signal_choice`, `signal_of`, `template_comparison`, `posterior_leftover`, `combine_leftover`,
`leftover(residuals=)`); `overtone.data.PE_FILES`; `scripts/run_event.py --signal/--posterior`;
`tests/test_pipeline_leftover.py`. Research code `docs/research/lvk-signal/code/`: `validate_posterior.py`,
`protected_blind.py`, `noise_identity.py`, `qscan.py`, `fig_qscan.py`, `table.py`, `fix_tpeak.py`, `fig_posterior.py`. Runs
`data/runs/<EVENT>-lvk_{smart_filters.pkl,summary.json,residual_whitened.npz,leftover_posterior.npz}`
(gitignored).
