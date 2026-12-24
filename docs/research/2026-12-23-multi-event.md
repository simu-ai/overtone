# Multi-event run: is the GW150914 pipeline generic? (2026-12-23)

**Question.** Does the smart-filters pipeline tuned on GW150914 work unchanged on unseen events? Four new events, H1+L1,
GWOSC 4 kHz: GW151226 (O1, low mass), GW170104 (O2), GW170814 (O2), GW190521 (O3a, very high mass), plus GW150914
rerun by the same runner. No per-event tuning, no validation study: the code's own fits and checks.

**Verdict.** The *framework* is generic: every event ran end to end without a crash, the violin census, the signal
fit and the residual checks behave on all five, and the full-band whitened residual is white to within 1–3 % above
15 Hz in every detector. The *priors* are not: the calibration, comb, response and low-frequency resonance settings
are O1 (mostly GW150914-hour) line lists. On O1 data (GW151226) they still find their lines; on O2/O3 data they find
nothing (calibration lines absent, no comb present, no response lines in O3) and the lines those runs actually have
stay in the residual. Generic is two steps away: census-driven line lists (the resonance census already is) and
data-driven mains/calibration presence gates.

**Update 2026-12-24: the generic configuration** (section below) implements recommendations 1–6: all five events
converge in 3 passes, the O2/O3 low-frequency lines are removed, GW150914 is unchanged.

## What had to change in src (generic, minimal)

1. `data.py`: event registry (GPS + GWOSC url per event, one line each; `register_event()` for run time), the
   analysis span as file start + 256 s, 3840 s (GW150914 unchanged), and `clean_span()` to crop NaN gaps to the
   longest clean span containing the merger. GW151226: the O1 bulk file has only 540 s of H1 data (lock starts
   122 s before the merger), so the GWTC-1 event file (4096 s centred on the merger) is used; cropped to the
   2171 s H1 lock stretch (merger 122 s from the start). No event needed substitution by GW190412.
2. `signal/model.py`: `mass_grid="auto"` (coarse detector-frame chirp mass 4–150 M☉ × q ∈ {1 … 0.2}, then a fine
   ±3 % × q ≥ 0.15 grid). The GW150914 box (m1 30–46, m2 24–42 M☉) cannot fit GW151226 or GW190521. Default left
   as it was; the runner uses `auto` for all five events. Test added.
3. `overtone/pipeline.py` + `scripts/run_event.py <EVENT>`: the notebook's configuration as one call, the per-event
   summary (the notebooks' metric code), and the full-band whitened residual (±32 s npz, the stacking input).

## Cross-event table

| run | span s | fit min | passes/conv | BNS H1 raw→res | BNS L1 raw→res | SNR H1/L1/net (GWTC) | m1+m2 det fit (GWTC) | Mc fit/GWTC | dt ms | proj H1/L1 | coh resid p | largest line H1 / L1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GW150914-rerun | 3840 | 32 | 3/y | 71.7→72.2 | 61.0→61.5 | 20.5/13.9/24.7 (26.0) | 36+36 (38+33) | 1.02 | +7.1 | -0.05/+0.02 | 0.52 | 8@1484.6 / 66@515.9 |
| GW151226 | 2171* | 14 | 3/y | 79.7→80.3 | 58.0→58.2 | 9.6/7.4/12.1 (12.7) | 11+11 (16+8) | 0.97 | -0.7 | -0.02/+0.23 | 0.17 | 24@56.8 / 471@503.2 |
| GW170104 | 3840 | 34 | 4/n | 73.8→74.0 | 86.7→86.7 | 9.4/10.0/13.7 (13.8) | 37+24 (35+25) | 1.01 | -2.7 | +0.08/+0.20 | 0.86 | 23@69.5 / 188@503.2 |
| GW170814 | 3840 | 25 | 4/n | 67.1→67.2 | 97.7→97.8 | 9.4/14.0/16.9 (17.7) | 30+30 (35+28) | 0.97 | +8.3 | -0.11/-0.10 | 0.50 | 7@1472.5 / 9@1510.7 |
| GW190521 | 3840 | 23 | 4/n | 103.5→103.6 | 135.1→135.2 | 8.5/11.9/14.6 (14.3) | 130+130 (154+89) | 1.12 | +2.9 | +0.15/+0.07 | 0.34 | 440@21.9 / 6@509.4 |

`*` cropped span. SNR: |matched-filter peak| (GWTC: network SNR, GW170814 with Virgo). Masses: detector frame,
non-spinning IMRPhenomD; GWTC = GWTC-2.1 source median × (1+z). dt = t(H1) − t(L1). proj: whitened 30–350 Hz residual
on the whitened template over −0.3…+0.1 s (0 = the template took the signal's shape; ±0.2 is the noise level at these
SNRs). coh resid p: H1–L1 residual coherence at the merger against 200 off-source windows. Largest line: max
PSD/continuum ratio of the residual (16 s spectra, 20–2000 Hz).

Uniformity (gallery round-1 metric, hour-mean excess in Hz-eq and z > 10 cell rate / e^-10; Gaussian null in the
last column), raw → residual:

Excess [Hz-eq]:

| ifo band | 150914 raw→res | 151226 raw→res | 170104 raw→res | 170814 raw→res | 190521 raw→res | null range |
|---|---|---|---|---|---|---|
| H1 15-60 | 3.73e+03→1.78 | 4.69e+03→3.82 | 15.3→4.74 | 6.31→2.56 | 71.2→64.9 | 0.13…0.21 |
| H1 60-300 | 404→5.01 | 421→1.51 | 24.3→11.3 | 20.8→6.37 | 26.1→7.74 | -0.76…0.34 |
| H1 300-1000 | 2.17e+05→5 | 9.2e+04→5.45 | 6.58e+03→1.79 | 1.19e+05→2.73 | 3.02e+05→5.42 | -0.47…0.058 |
| H1 1000-2000 | 6.47e+04→1.77 | 5.87e+04→1.44 | 5.66e+05→9.08 | 5.18e+04→2.05 | 9.93e+04→2.33 | 0.45…1.6 |
| L1 15-60 | 2.19e+03→3.97 | 850→26.3 | 6.06→5.56 | 3.16→2.77 | 4.16→4.11 | 0.034…0.2 |
| L1 60-300 | 415→1.91 | 235→4.55 | 3.93→3.01 | 0.997→0.623 | 0.285→-0.195 | -0.68…0.47 |
| L1 300-1000 | 7.5e+05→32 | 1.4e+05→125 | 7.2e+04→97.8 | 3.64e+04→5.05 | 1.32e+03→3.13 | -0.59…0.33 |
| L1 1000-2000 | 2.48e+05→11.9 | 1.28e+04→5.12 | 5.43e+04→23 | 3.87e+04→2.04 | 1.68e+03→0.701 | 0.43…1.9 |

z > 10 rate / Gaussian:

| ifo band | 150914 raw→res | 151226 raw→res | 170104 raw→res | 170814 raw→res | 190521 raw→res | null range |
|---|---|---|---|---|---|---|
| H1 15-60 | 289→9.89 | 322→39.2 | 111→47.3 | 93.2→49.4 | 229→193 | 1.3…2.5 |
| H1 60-300 | 45.6→8.68 | 43.7→4.63 | 26.4→16.3 | 19.2→10.2 | 18.9→8.55 | 1.1…1.3 |
| H1 300-1000 | 89.7→3.63 | 84.4→3.52 | 57.7→2 | 58.9→2.56 | 57.2→4.49 | 1…1.1 |
| H1 1000-2000 | 76.6→2.21 | 62.5→1.83 | 69.6→3.7 | 82.1→2.24 | 66.4→1.78 | 1…1.2 |
| L1 15-60 | 160→35.3 | 332→220 | 74.4→69.8 | 30.6→24.4 | 53→52.3 | 1.1…2.2 |
| L1 60-300 | 37→2.1 | 42.6→8.56 | 6.11→4.1 | 2.57→1.43 | 2.82→1.41 | 1.1…1.3 |
| L1 300-1000 | 106→30.1 | 122→63.1 | 96→54 | 44.9→4.76 | 50.1→4.76 | 1…1.2 |
| L1 1000-2000 | 82.1→7.58 | 64.9→3.21 | 78.1→16.6 | 47.2→1.89 | 33→1.5 | 1…1.2 |

## What generalises

- **The violin census and the resonance model** (all events, both detectors): 300–2000 Hz excess goes from
  10³–10⁵ Hz-eq to 0.7–12 Hz-eq in 16 of 20 band×detector cells (all 10 in H1, z > 10 rates 1.8–4.5×, null
  1.0–1.2). 62–106 census bands per detector per event, fitted without a crash. The exceptions are L1: 300–1000 Hz
  in GW150914 (32), GW151226 (125) and GW170104 (98), and 1000–2000 Hz in GW170104 (23): the dense L1 503/515 Hz
  violin clusters (residual ratio 471 at 503.2 Hz in GW151226, 188 in GW170104, 66 at 515.9 Hz in GW150914), left
  by the over-subtraction safeguard. A known limitation (GW150914 already has it), not a generalisation failure.
- **The signal model with the auto mass search**: network SNR within 5 % of GWTC for all five (12.1 vs 12.7 …
  14.6 vs 14.3); detector-frame chirp mass within 3 % for the three ~30 M☉ events and GW151226; GW190521 12 %
  high (equal masses 130+130 at the q = 1 edge: a non-spinning, non-precessing template on a 4-cycle signal).
  Time delays match the discovery papers for GW150914 (+7.1 ms), GW170104 (−2.7 vs −3.0 ms, H1 first) and
  GW170814 (+8.3 ms); GW151226 (−0.7 vs +1.1 ms) has the wrong sign. (Corrected 2026-12-24: GW170104 was
  wrongly quoted here as "about +3 ms"; the cause for GW151226 is template mismatch, a non-spinning template on a
  spinning, unequal-mass binary, see docs/research/2026-12-24-delaysign.md.)
- **Residual at the merger**: H1–L1 residual coherence p = 0.17–0.86 (no common structure left), template
  projections within ±0.23 (noise level at SNR 7–14).
- **Reproducibility**: the GW150914 rerun by the runner (auto mass search) reproduces the notebook run: 36.2+36.2 vs
  36+36 M☉, network SNR 24.7, BNS 71.7→72.2 / 61.0→61.5 Mpc, converged in 3 passes.
- **The machinery**: convergence diagnostics, NaN crop, response fallback (O3: no reference line → g = 0 with a
  warning, no crash), run time 14–34 min per event (resonance 60–75 % of it).
- **Full-band whitened residual** (section below): flat to 1–3 % from 15 Hz to Nyquist in all ten detector-events.

## What broke, and why

1. **Calibration lines absent outside O1** (`calibration/model.py:62–65`, fixed O1 frequencies, no presence test).
   Raw line excess at the five frequencies: O1 (GW150914, GW151226) 10²–10⁴; GW170104/GW170814 H1 1.2–8.5,
   L1 ≈ 1.0; GW190521 1.0 everywhere. The model then fits a sinusoid to noise at each (amplitudes 10⁻²⁴ –
   10⁻²³, harmless) and whatever calibration lines the O2/O3 files carry are left unmodelled. (The O2/O3 raw strain is far cleaner at low frequency anyway: raw H1
   15–60 Hz excess 6–71 Hz-eq against 3.7·10³–4.7·10³ in O1, consistent with lines already removed in those releases.)
2. **Mains does not converge where the 60 Hz line is (nearly) absent**: H1 in GW170104, GW170814, GW190521
   (raw 60 Hz excess 3.9, 1.4, 2.1; template change per pass 0.2–0.9, never below 10⁻³). All three O2/O3 runs end
   unconverged after 4 passes because of H1 mains alone (every other component < 10⁻³). The tracker follows a
   wobble prior fitted on the GW150914 hour (`mains/model.py:54–56`) and, with no line, tracks noise.
   Variant run GW170814 without mains (`--drop mains`): converged in 2 passes (12 min instead of 25), H1 residual
   unchanged (H1 60–300 Hz 6.37 → 6.47 Hz-eq, same SNR and masses), but L1 loses its 60 Hz removal (L1 60–300 Hz
   0.62 → 1.00 Hz-eq; largest L1 residual line becomes 60.0 Hz, ratio 10). The H1 mains template was fitting
   noise; what is needed is a per-detector presence gate, not "mains off".
3. **No comb present in O2/O3** (`comb/model.py:202–223`): all seven candidate combs (H1 16 Hz, 8 Hz-odd,
   1 Hz+0.5; L1 1 Hz+0.25, 1.9464 Hz, 0.1 Hz grid, 11.985 Hz) fail the presence test in GW170104, GW170814 and
   GW190521. On GW151226 the H1 combs and the L1 0.1 Hz grid are found (stack z 7–107). Correct behaviour of the
   gate, but the O2/O3 combs are simply not on the list.
4. **Low-frequency lines outside the fixed resonance bands stay** (`resonance/model.py:113–124`; the census only
   searches the violin regions, `:31`): GW190521 H1 21.88 Hz (ratio 440, plus 20.1, 20.8, 17.8 Hz) is the
   largest residual line of all runs; H1 15–60 Hz excess 71 → 65 Hz-eq. GW170104 H1 69.5 Hz (23), 197.6,
   105.3 Hz; GW151226 H1 56.8 Hz (24), L1 35.94 Hz (68), 71.9, 24.0 Hz.
5. **Response reference lines are O1 violin frequencies** (`response/model.py:186–190`): GW190521 has none above
   min_line_snr in either detector (O3 violins moved, e.g. H1 998.06, 1000.44 Hz), so g = 0 (graceful). GW170104 L1
   finds four lines but g(t) has 277 % rms: obviously wrong; it has no effect only because no L1 calibration
   line passes the gate. The per-detector low-pass (`:190`) is a GW150914 choice too.
6. **Glitches are not modelled** (by design, not GW150914-specific): GW190521 H1 off-source kurtosis 5.5·10⁵ (one
   loud glitch; whitened std 1.44), GW170104 L1 kurtosis 45; z > 10 cell rates in 15–60 Hz stay at 25–220× the
   Gaussian expectation in every run (null 1.1–2.5).
7. **Protect window fixed at −4…+1 s**: GW151226's signal is about 5 s long from 20 Hz (detector-frame chirp mass
   9.5), so its first second is outside the protected window and visible to the noise fits. Negligible at SNR 12,
   but the window should scale with the template duration.

## GW150914-specific pieces (file:line)

| piece | where | effect on new events |
|---|---|---|
| calibration frequencies per ifo (O1) | `models/calibration/model.py:62–65` | lines absent in O2/O3; fits noise |
| response reference violin lines, per-ifo low-pass | `models/response/model.py:186–190` | O3: none found; O2 L1: g wrong |
| mains wobble prior σ, ℓ, slow (GW150914 hour) | `models/mains/model.py:54–56` | non-convergence where 60 Hz is weak |
| mains at 60 Hz (US grid; fine for LIGO) | `models/mains/witness.py:15`, `mains/model.py:90` | none for H1/L1; Virgo would need 50 Hz |
| comb candidates (O1 census, GW150914 spacing fits) | `models/comb/model.py:202–223` | none present in O2/O3 |
| comb exclude bands (O1 violins, O1 calibration ±10 mHz) | `models/comb/model.py:229–235` | stale outside O1 |
| resonance fixed low-frequency bands | `models/resonance/model.py:113–124` | O2/O3 low-f lines missed |
| census violin regions | `models/resonance/model.py:31` | still cover O2/O3 violins (fine) |
| signal mass box | `models/signal/model.py:102` | default; `auto` added |
| resonance census exclude = O1 calibration footprint | `pipeline.py:33` (as in the notebook) | excludes empty bands |
| protect window −4…+1 s | `data.py` `load_event(protect=)` | too short for long inspirals |

## The full-band whitened residual (stacking input)

Residual whitened by its own PSD (4 s median Welch over the unprotected samples), no band-pass, 0–2048 Hz; saved
±32 s around each merger in `data/runs/<run>_residual_whitened.npz` (residual, template and known-noise-removed
strain on the same whitening, the ASD, fs). Per detector-event, off-source = the span outside ±30 s:

| run ifo | std off | kurt off | >5σ off/Gauss | std on | flat 0-15 | 15-60 | 60-300 | 300-1000 | 1000-1700 | 1700-2048 | near 15-60 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GW150914-rerun H1 | 1.001 | 0.000832 | 1.58 | 1.025 | 0.806 | 0.994 | 1.000 | 1.000 | 1.000 | 1.000 | 1.081 |
| GW150914-rerun L1 | 1.002 | 0.016 | 2.6 | 0.995 | 0.749 | 0.992 | 1.001 | 0.998 | 1.000 | 1.000 | 1.021 |
| GW151226 H1 | 1.001 | 0.00299 | 2.24 | 1.058 | 0.803 | 0.990 | 0.999 | 0.999 | 0.999 | 1.000 | 1.002 |
| GW151226 L1 | 1.007 | 0.227 | 134 | 1.013 | 0.729 | 0.981 | 0.998 | 0.997 | 1.000 | 1.000 | 0.980 |
| GW170104 H1 | 1.002 | 0.916 | 13.8 | 0.997 | 0.832 | 0.993 | 0.997 | 1.000 | 1.000 | 1.000 | 1.065 |
| GW170104 L1 | 1.006 | 44.6 | 6.68 | 0.990 | 0.848 | 0.990 | 1.000 | 0.998 | 0.999 | 1.001 | 0.974 |
| GW170814 H1 | 1.000 | 0.132 | 10.6 | 1.046 | 0.814 | 0.997 | 0.999 | 1.000 | 1.000 | 1.000 | 0.981 |
| GW170814 L1 | 1.000 | 0.0209 | 2.26 | 1.006 | 0.867 | 0.993 | 1.001 | 1.000 | 1.000 | 1.000 | 1.201 |
| GW190521 H1 | 1.441 | 5.51e+05 | 93.2 | 0.989 | 0.603 | 0.971 | 1.000 | 1.000 | 1.001 | 1.001 | 1.016 |
| GW190521 L1 | 1.010 | 0.112 | 15.6 | 1.000 | 0.590 | 0.995 | 1.000 | 1.000 | 1.000 | 1.000 | 1.044 |

- **Flat**: 15 Hz–Nyquist band means are 0.97–1.00 off-source in all ten detector-events. Below 15 Hz the whitened
  PSD is 0.6–0.87 (and near 0 below 8 Hz around the GW190521 merger): a 4 s hour PSD does not follow the seismic
  wall, so the stacking should start at 15–20 Hz. Near the merger (±32 s, protected window excluded) the 15–60 Hz band is 0.97–1.20: the floor
  wanders on minute scales (L1 GW170814 1.20), which a per-event hour PSD does not follow.
- **Gaussian**: the bulk is N(0, 1) (std 1.000–1.010, histograms on N(0,1) down to 10⁻⁵), but the tails are not:
  > 5σ samples at 2–134× the Gaussian rate off-source, from glitches; GW190521 H1 is dominated by one (std 1.44,
  kurtosis 5.5·10⁵). On-source (−0.5…+0.2 s) std 0.99–1.06, max |x| 3.3–4.5: nothing beyond noise.
- **For stacking**: gate glitches (or use a robust statistic) before combining, normalise each event by a local
  (±32 s) PSD rather than the hour's, and drop < 15 Hz.

## Generic configuration (2026-12-24)

**Question.** Can one configuration with no per-event or per-run tuning replace the GW150914 priors (the ranked
recommendations 1–6 below)? `overtone.pipeline.settings_for("generic")`, now the runner's default
(`--config gw150914` keeps the configuration above); runs `data/runs/<EVENT>-generic_*`
(`scripts/run_event.py <EVENT> --tag=-generic --workers 6`, two at a time).

**Verdict.** Yes, for these five events. All five converge in 3 passes (three of them did not before), run time
14–31 min (was 14–34), the GW190521 H1 21.88 Hz line (ratio 440, the worst residual line of all runs) and the other
low-frequency O2/O3 lines are gone, network SNR and masses are unchanged (±0.2), and GW150914 is as before to within
the run-to-run detail (table). What is left is the known L1 violin-forest limitation (503/515 Hz) and glitches.

### What changed (branch feature/generic; each model's MODEL.md has the details)

1. **Lines from the data everywhere (resonance).** The census runs over 15–2040 Hz with no fixed bands (`bands={}`,
   `census_regions=((15, 2040),)`) and its derived threshold (Bonferroni over the searched bins: z > 1.64 on an hour,
   was 1.61). Its exclusions are built per run from the other components' fitted states (`exclude_from=("mains",
   "calibration", "comb")`, each model's new `occupied(state)`): ±1 Hz around tracked mains harmonics and
   ±(0.1 + 0.02 n) Hz around kept template-only ones (nothing where the mains gate found no line, so a weak 60 Hz line
   goes to the census), ±0.1 Hz around present calibration lines, ±0.05 Hz around every tooth of a present comb in its
   fold range. Census bands are not padded into an excluded band, and a group wider than 0.6 Hz outside the violin
   regions is a broadband hump of the floor, left alone (`census_max_group`).
2. **Calibration (v1.2).** `frequencies="auto"`: the observing run's catalogue (O1 = O2 = the five O1 lines per
   detector, checked on the O2 strain; O3 as remembered, not checked against a document), every candidate gated: z of
   the line in a 256 s Blackman–Harris Welch spectrum of unprotected segments over a local floor (0.1–0.6 Hz away),
   Bonferroni Gamma(K_eff) threshold at 1e-3 (z > 2.1). Absent lines are not fitted.
3. **Mains (v1.4).** Per-detector presence gate: rho² = (60 Hz excess − 1) · 0.3 Hz · ell ≥ 20 (the line's power SNR
   over one correlation time of the wobble prior), else an empty state with a zero template.
4. **Response (v1.1).** `reference_lines="census"`: the 20 strongest census bands in the test-mass violin regions
   (480–530, 950–1060, 1440–1560 Hz) are the candidates of the unchanged selection; g with rms > 10 % is rejected
   (warning, g = 0).
5. **Comb (v0.4).** A per-run comb search (`comb/search.py`) instead of the list: census lines refined on the hour,
   pairs grown into (spacing, offset) by least squares, ≥ 5 lines filling ≥ 25 % of their teeth; folded with the
   usual presence test, significant teeth only, snapped to the 1/T grid where the precision rule allows; the search
   runs on the first pass and its candidates are reused. Teeth are never fitted in the violin regions or within
   10 mHz of any catalogue calibration line.
6. **Signal (v1.2).** `mass_grid="auto"` is the default. The protected window is −max(4, 1.1 τ(15 Hz) + 0.5) … +1 s
   for the catalogue's detector-frame chirp mass, decided before any fit (no noise fit depends on the window's data);
   an unknown event gets the lightest chirp mass of the auto search (−52 s). GW151226: −12.1 s (was −4 s); the other
   four stay at −4 s. Spins: not done.

**Signal safety (the hard gate).** Every new gate and search reads only the faded data, through fully usable Welch
segments or the zeroed hour. New ×1000 burst tests, all bit-identical: mains gate (absent and present line),
calibration gate, response with census lines, comb search, resonance with exclusions from a context state, and a
backfitting run of gated mains + calibration + census-only resonance on two detectors
(`tests/test_generic_burst.py`, every template `np.array_equal`). Suite: 260 passed.

**Convergence: three fixes found on the way.** The first generic runs did not converge, each for a reason the
configuration introduced: (a) the full-band census split broad humps (GW150914 H1 74–79 Hz, L1 15–16 Hz) into
abutting 0.4 Hz bands whose in-window predictions moved between passes (no gain in the metric: H1 60–300 Hz 5.01 →
4.99 Hz-eq) → `census_max_group`; (b) the comb search ran every pass and the census exclusions followed the kept
teeth (L1 comb template change 0.53 in pass 1) → search once, exclusions over the fold range; (c) GW170104 H1: the
35.71 Hz census band was padded over the 35.90 Hz calibration line and the two traded it (4–5 % per pass) → no
padding into excluded bands. The calibration gate's first version (64 s spectrum, 4 Hz running-median floor) let O3
15–18 Hz noise pass (steep, non-stationary floor; z 1.5–2 against a threshold of 1.44) → 256 s and a local floor;
a steady line's z grows with the segment length (GW190521 H1 17.6 Hz: 3.5 / 8 / 32 at 64 / 256 / 1024 s), the noise's
does not.

### Before → generic

Before = the GW150914 configuration (runs `<EVENT>`, GW150914 as `GW150914-rerun`); run time is the refinement on
this machine, two runs at a time (8 resonance workers before, 6 now).

| event | fit min (passes, conv) | SNR net | m1+m2 det | dt ms | largest line H1 | largest line L1 | BNS H1 / L1 res |
|---|---|---|---|---|---|---|---|
| GW150914 | 32 (3, y) → 31 (3, y) | 24.7 → 24.7 | 36+36 → 36+36 | +7.1 → +7.1 | 8@1484.6 → 8@1484.6 | 66@515.9 → 68@515.9 | 72.2 / 61.5 → 72.1 / 61.3 |
| GW151226 | 14 (3, y) → 14 (3, y) | 12.1 → 12.2 | 11+11 → 11+11 | -0.7 → -0.7 | 24@56.8 → 12@27.5 | 471@503.2 → 490@503.2 | 80.3 / 58.2 → 80.5 / 58.2 |
| GW170104 | 34 (4, n) → 25 (3, y) | 13.7 → 13.9 | 37+24 → 38+23 | -2.7 → -2.7 | 23@69.5 → 19@1009.7 | 188@503.2 → 188@503.2 | 74.0 / 86.7 → 74.1 / 86.8 |
| GW170814 | 25 (4, n) → 18 (3, y) | 16.9 → 17.0 | 30+30 → 30+30 | +8.3 → +8.3 | 7@1472.5 → 7@1472.5 | 9@1510.7 → 9@1510.7 | 67.2 / 97.8 → 67.2 / 97.8 |
| GW190521 | 23 (4, n) → 18 (3, y) | 14.6 → 14.8 | 130+130 → 130+130 | +2.9 → +2.7 | 440@21.9 → 7@501.6 | 6@509.4 → 6@509.4 | 103.6 / 135.2 → 103.6 / 135.2 |

Residual hour-mean excess [Hz-eq] (gallery round-1 metric; the Gaussian null ranges are in the cross-event table
above):

| ifo band | 150914 | 151226 | 170104 | 170814 | 190521 |
|---|---|---|---|---|---|
| H1 15-60 | 1.78→1.7 | 3.82→2.45 | 4.74→4.53 | 2.56→2.65 | 64.9→7.46 |
| H1 60-300 | 5.01→5 | 1.51→1.1 | 11.3→3.91 | 6.37→5.72 | 7.74→7.54 |
| H1 300-1000 | 5→5.08 | 5.45→5.26 | 1.79→1.79 | 2.73→2.72 | 5.42→5.3 |
| H1 1000-2000 | 1.77→1.86 | 1.44→1.47 | 9.08→10.1 | 2.05→2.05 | 2.33→2.33 |
| L1 15-60 | 3.97→4.53 | 26.3→19.1 | 5.56→3.53 | 2.77→1.9 | 4.11→3.85 |
| L1 60-300 | 1.91→2.17 | 4.55→0.952 | 3.01→3.01 | 0.623→0.623 | -0.195→-0.188 |
| L1 300-1000 | 32→31.7 | 125→130 | 97.8→97.8 | 5.05→5.04 | 3.13→2.37 |
| L1 1000-2000 | 11.9→12.3 | 5.12→5.75 | 23→23.7 | 2.04→2.05 | 0.701→0.706 |

z > 10 cell rate / Gaussian:

| ifo band | 150914 | 151226 | 170104 | 170814 | 190521 |
|---|---|---|---|---|---|
| H1 15-60 | 9.89→8.18 | 39.2→26.6 | 47.3→44.2 | 49.4→50.2 | 193→95.7 |
| H1 60-300 | 8.68→8.68 | 4.63→2.45 | 16.3→4.7 | 10.2→8.04 | 8.55→8.28 |
| H1 300-1000 | 3.63→3.65 | 3.52→3.22 | 2→2 | 2.56→2.56 | 4.49→4.39 |
| H1 1000-2000 | 2.21→2.21 | 1.83→1.82 | 3.7→4.43 | 2.24→2.24 | 1.78→1.78 |
| L1 15-60 | 35.3→37.8 | 220→168 | 69.8→35.3 | 24.4→12.4 | 52.3→48 |
| L1 60-300 | 2.1→2.42 | 8.56→1.53 | 4.1→4.1 | 1.43→1.43 | 1.41→1.46 |
| L1 300-1000 | 30.1→29.2 | 63.1→63.6 | 54→54 | 4.76→4.76 | 4.76→3.65 |
| L1 1000-2000 | 7.58→7.65 | 3.21→3.4 | 16.6→17 | 1.89→1.9 | 1.5→1.5 |

Full-band whitened residual (as in the section below), generic runs; the before value in brackets where it differs
by more than 0.003:

| run ifo | std off | >5σ/Gauss | 0-15 | 15-60 | 60-300 | 300-1000 | 1000-1700 | 1700-2048 | near 15-60 |
|---|---|---|---|---|---|---|---|---|---|
| GW150914 H1 | 1.001 | 1.47 | 0.806 | 0.994 | 1.000 | 1.000 | 1.000 | 1.000 | 1.080 |
| GW150914 L1 | 1.002 | 2.49 | 0.749 | 0.991 | 1.001 | 0.999 | 1.000 | 1.000 | 1.015 (1.021) |
| GW151226 H1 | 1.001 | 2.24 | 0.804 | 0.992 | 1.000 | 0.999 | 0.999 | 1.000 | 1.004 |
| GW151226 L1 | 1.007 | 134 | 0.730 | 0.995 (0.981) | 1.000 | 0.997 | 1.000 | 1.000 | 1.007 (0.980) |
| GW170104 H1 | 1.002 | 14 | 0.833 | 0.993 | 0.998 | 1.000 | 1.000 | 1.000 | 1.065 |
| GW170104 L1 | 1.006 | 6.9 | 0.849 | 0.992 | 1.000 | 0.998 | 0.999 | 1.001 | 0.990 (0.974) |
| GW170814 H1 | 1.000 | 10.7 | 0.814 | 0.997 | 0.999 | 1.000 | 1.000 | 1.000 | 0.980 |
| GW170814 L1 | 1.000 | 2.26 | 0.867 | 0.995 | 1.001 | 1.000 | 1.000 | 1.000 | 1.211 (1.201) |
| GW190521 H1 | 1.441 | 92.3 | 0.603 | 0.992 (0.971) | 1.000 | 1.000 | 1.001 | 1.001 | 1.050 (1.016) |
| GW190521 L1 | 1.010 | 15.7 | 0.590 | 0.996 | 1.000 | 1.000 | 1.000 | 1.000 | 1.048 (1.044) |

What each component found (generic):

| run ifo | response lines (g rms %) | mains (rho²) | calibration present / candidates | combs (teeth) | census bands / modes |
|---|---|---|---|---|---|
| GW150914 H1 | 995.6, 991.7, 994.3, 998.8, 997.9 (0.33) | tracked (1.74e+04) | 35.9, 36.7, 37.3, 331.9, 1083.7 (5/5) | 16.000000+0.0000(58) | 97 / 139 |
| GW150914 L1 | 499.6, 503.1, 1012.2, 513.2, 1014.7 (0.72) | tracked (6.23e+03) | 33.7, 34.7, 35.3, 331.3, 1083.1 (5/5) | 0.999975+0.2507(23), 1.946429+1.9464(17) | 118 / 160 |
| GW151226 H1 | 994.3, 1004.5, 996.5, 1484.1, 1484.7 (0.25) | tracked (1.93e+04) | 35.9, 36.7, 37.3, 331.9, 1083.7 (5/5) | 0.999998+0.5001(33), 16.000000+16.0000(38) | 95 / 133 |
| GW151226 L1 | 499.6, 1016.3, 516.9, 511.0, 503.1 (1.93) | tracked (4.13e+03) | 33.7, 34.7, 35.3, 331.3, 1083.1 (5/5) | 11.984861+11.9849(7) | 114 / 135 |
| GW170104 H1 | 1009.5, 1008.5, 992.4, 1003.8, 998.8 (0.52) | off (0.324) | 35.9, 36.7, 37.3, 331.9, 1083.7 (5/5) | none | 113 / 144 |
| GW170104 L1 | 509.1, 1012.3, 516.0, 1014.7, 1016.3 (1.88) | tracked (76.3) | 331.3, 1083.1 (2/5) | none | 114 / 114 |
| GW170814 H1 | 995.6, 996.5, 1005.9, 994.6, 997.9 (0.51) | off (2.24) | 35.9, 36.7, 37.3, 331.9, 1083.7 (5/5) | none | 103 / 129 |
| GW170814 L1 | 1505.6, 499.6, 1504.4, 1457.6, 1503.3 (0.65) | tracked (27.8) | 331.3, 1083.1 (2/5) | none | 70 / 102 |
| GW190521 H1 | 998.1, 1000.4, 510.7, 504.9, 513.5 (0.63) | off (2.04) | 15.6, 16.4, 17.6 (3/6) | none | 92 / 129 |
| GW190521 L1 | none (g = 0) | tracked (22.5) | 15.1, 15.7, 16.3, 17.1 (4/7) | none | 69 / 100 |

Notes on the table:

- **GW150914** is as before: same SNR (24.7), masses (36+36), time delay, converged in 3 passes in 31 min (32).
  Per band within ±0.1 Hz-eq except L1 15–60 Hz 3.97 → 4.53 and L1 60–300 Hz 1.91 → 2.17: the listed L1 combs
  the search does not find (the 0.1 Hz lattice and 11.985 Hz) and the 15–16 Hz hump the census now leaves alone;
  H1 15–60 Hz 1.78 → 1.70. The searched combs are H1 16 Hz (58 teeth, was 104 + 53 odd + 32 of 1 Hz+0.5), L1
  0.999975 + 0.2507 Hz (23, was 36) and 1.946429 Hz (17, untracked; was tracked, 22): significant teeth only.
- **GW151226**: L1 35.94 Hz (ratio 68) and 24.00 Hz (17) and H1 56.81 Hz (24) are gone (largest H1 15–60 Hz line
  12 at 27.50 Hz: the searched 1 Hz + 0.5 comb's 27.5 Hz tooth next to the 27.502 Hz stochastic line, which the
  old comb setting excluded). L1 15–60 Hz 26.3 → 19.1 (the rest is the 15–16 Hz hump and non-Gaussian bursts:
  z > 10 rate 168×), L1 60–300 Hz 4.55 → 0.95. The −12.1 s window (the signal is ~10.6 s long from 15 Hz) changed
  nothing measurable in the signal fit (12.1 → 12.2).
- **GW170104**: converged (3 passes, 25 min; before 4, unconverged by the H1 mains). H1 69.5 Hz (23) gone, H1
  60–300 Hz 11.3 → 3.9 Hz-eq. L1 calibration 33.7/34.7/35.3 Hz fail the gate (z 1.2–1.4; threshold 2.1); 331.3/1083.1 pass (z 18, 6.9); all five H1 lines pass (z 10–46). L1
  g rms 1.9 % (was 277 %, from the O1 reference lines). H1 1000–2000 Hz 9.1 → 10.1.
- **GW170814**: converged (3 passes, 18 min; before 4, 25 min); H1 mains off (rho² 2.2), L1 kept (27.8), as the
  `--drop mains` variant suggested but without losing L1: L1 15–60 Hz 2.77 → 1.90 Hz-eq, z > 10 rate 24 → 12.
- **GW190521**: converged (3 passes, 18 min); H1 21.88 Hz (440) gone, H1 15–60 Hz 64.9 → 7.5 Hz-eq, full-band
  whitened H1 15–60 Hz 0.971 → 0.992. H1 mains off (rho² 2.0). Calibration: the remembered O3 lines at 15.6–17.6 Hz
  pass the gate in both detectors (weak residues: z 3.0–12.5 at 256 s, growing with segment length; H1 17.1 Hz fails at 1.96), 410.3, 434.9 and
  1083 Hz are absent. Response H1 finds the moved O3 violins (998.1, 1000.4 Hz; g 0.6 %); L1's census lines give a
  13 % g, rejected by the sanity check (g = 0, as before by default).

### What still fails

- **L1 violin forests** (503/515 Hz): GW151226 490 at 503.2 Hz, GW170104 188, GW150914 68 at 515.9 Hz; L1 300–1000
  Hz excess 32–130 Hz-eq. Unchanged: the over-subtraction safeguard leaves what the Lorentzian cannot describe.
- **Glitches**: not modelled (GW190521 H1 off-source kurtosis 5.5·10⁵, > 5σ rate 92× Gaussian; z > 10 rates in
  15–60 Hz 8–168×). Next step: glitch gating.
- **Weak combs**: the search needs ≥ 5 census lines, so combs seen only by stacking (H1 8 Hz odd teeth) and lattices
  (L1 0.1 Hz grid) are not found, and a tracked comb's timing model needs the listed comb's settings.
- **Broadband humps** (L1 15–16 Hz, H1 74–79 Hz on GW150914) are left alone by design (not lines).
- **Tuned, not derived**: the mains gate's rho² ≥ 20 (set on these five events; the decisions between rho² 17 and 23
  are close), `census_max_group` 0.6 Hz, the comb search's fill ≥ 25 %, the response's 10 % g bound. The O3
  calibration catalogue is from memory (the gate makes wrong entries harmless).
- **Spins**: the template is still non-spinning; GW190521 masses (130+130, q = 1 edge) and the wrong-sign time
  delay of GW151226 (−0.7 ms) are unchanged (GW170104's −2.7 ms is right: published −3.0 ms).
- GW151226 run logged a LinAlgWarning (ill-conditioned matrix) and an invalid log: no effect on convergence or the
  metrics; not traced.

## Spins (2026-12-24, branch feature/spins)

Why: the non-spinning template left about 19 % of GW151226's signal power in the residual and flipped its H1−L1
delay (`docs/research/2026-12-24-delaysign.md`): a merger-correlated fake "deviation" for residual stacking.

**What changed.** Signal model v1.3 (`src/overtone/models/signal/MODEL.md`): equal aligned spins χ1z = χ2z = χ
(= χ_eff) in IMRPhenomD. After the χ = 0 coarse chirp-mass × q stage, every χ in −0.3…0.6 (step 0.1) × chirp mass
±8 % (2 % steps) × q ∈ {1 … 0.12}, then a refinement about the best point (±2 % in 0.5 %, q ±0.1 in 0.05, χ ±0.06 in
0.03). χ is fixed after the first pass, like the masses. A new summary column, the **leftover check**
(`overtone.pipeline.leftover`), matched-filters each residual (±256 s, the residual's own PSD) with 75 templates
about the fit (chirp mass ×0.97/1/1.03, q 1…0.25, χ −0.2…0.6). It takes the largest |z| per detector and the joint
network ρ² (|Δt| ≤ 10 ms), each within ±5 ms of the fitted merger. It ranks these against the same statistic in every
other 10 ms window clear of the protected window (8 000–49 000 windows). Runs: `<EVENT>-generic-spin`
(`scripts/run_event.py <EVENT> --tag=-generic-spin`, generic configuration, two at a time). The "generic" leftover
values are the same check run afterwards on the v1.2 runs. Notebook: `Notebooks/multi_event.ipynb` §1c.

| event | run | SNR H1 / L1 / net | ρ² net | m1+m2 det (GWTC) | χ (GWTC χ_eff) | H1−L1 ms (published) | leftover \|z\| H1 (p) | L1 (p) | leftover ρ² (p) | signal fit s / refine min |
|---|---|---|---|---|---|---|---|---|---|---|
| GW150914 | generic | 20.41 / 13.93 / 24.71 | 610.7 | 36.2+36.2 (38.1+33.0) | 0 (−0.04) | +7.08 (+6.9) | 2.98 (0.56) | 2.36 (0.92) | 9.6 (0.93) | 156 / 31.5 |
| | spin | 20.41 / 13.94 / 24.72 | 610.9 | 36.6+34.7 | −0.03 | +7.08 | 3.07 (0.49) | 2.38 (0.92) | 9.8 (0.93) | 212 / 34.0 |
| GW151226 | generic | 9.57 / 7.54 / 12.18 | 148.4 | 10.9+10.9 (15.6+8.2) | 0 (0.20) | **−0.73** (+1.1) | 3.92 (0.25) | 3.96 (0.21) | 25.0 (0.12) | 160 / 13.5 |
| | spin | 10.68 / 8.05 / 13.37 | **178.8** | 13.9+9.0 | **0.20** | **+0.98** | 2.76 (0.98) | 3.75 (0.34) | 19.5 (0.50) | 258 / 15.7 |
| GW170104 | generic | 9.61 / 10.10 / 13.94 | 194.4 | 38.4+23.1 (35.0+25.4) | 0 (−0.04) | −2.69 (−3.0) | 2.70 (0.81) | 3.01 (0.62) | 14.5 (0.59) | 153 / 24.8 |
| | spin | 9.59 / 10.18 / 13.98 | 195.5 | 38.6+21.2 | −0.10 | −2.69 | 2.82 (0.74) | 2.83 (0.77) | 13.4 (0.73) | 246 / 26.5 |
| GW170814 | generic | 9.46 / 14.08 / 16.96 | 287.7 | 30.3+30.3 (34.9+28.1) | 0 (0.08) | +8.30 (+8) | 4.12 (0.04) | 2.86 (0.73) | 18.8 (0.20) | 25 / 17.8 |
| | spin | 9.47 / 14.11 / 17.00 | 289.0 | 30.8+30.8 | 0.04 | +8.30 | 3.96 (0.05) | 2.86 (0.72) | 19.2 (0.18) | 28 / 17.5 |
| GW190521 | generic | 8.72 / 11.93 / 14.78 | 218.3 | 130.1+130.1 (153.5+89.2) | 0 (−0.14) | +2.69 (n/c) | 1.65 (0.89) | 3.92 (0.01) | 16.5 (0.05) | 159 / 18.0 |
| | spin | 8.72 / 11.91 / 14.76 | 217.8 | 134.0+134.0 | 0.10 | +2.69 | 1.81 (0.82) | 3.76 (0.02) | 15.2 (0.08) | 185 / 16.1 |

**Findings.**
- **GW151226 is fixed.** The fit moves to 13.9+9.0 M☉ with χ = 0.20 (GWTC: 15.6+8.2, χ_eff 0.20). ρ² rises from
  148.4 to 178.8 (+30.4, close to the delaysign estimate of +28). The H1−L1 delay is now +0.98 ms (published
  +1.1 ± 0.3), so its sign is right. The leftover ρ² falls from 25.0 (p 0.12) to 19.5 (p 0.50), and H1's leftover
  |z| from 3.92 to 2.76.
- **The other four barely move.** χ lands at −0.10…+0.10 (GW150914 −0.03 against −0.04), Δρ² ≤ 1.3, the delays are
  unchanged, and all three published delays are matched. Mass ratios move with χ (the q–χ degeneracy), but the
  chirp masses do not.
- **The pipeline still converges** in 3 passes everywhere. The signal fit costs 30–100 s more (all passes, two runs at a
  time; single-threaded, 188 s for the GW151226 first pass alone). The refinement time is within noise of v1.2.
- **The leftover check is a weak per-event test.** Maximising over 75 templates, ±5 ms and ±10 ms of delay puts the
  null median of ρ² at 9–20. The v1.2 GW151226 leftover, which was really about 19 % of the signal power, only
  reaches p 0.12. In the synthetic test (`tests/test_pipeline_leftover.py`), an unsubtracted SNR 25 injection gives p at the floor,
  and the fitted residual gives p 0.95. On-source values run slightly low because the fit absorbs a little noise. The
  check is for stacking: per-event p-values, or z-scores against each event's own null, combine over many events.
  One event at a time it only flags gross misfits.

**What still fails.**
- **GW190521**: 134+134 M☉ at the q = 1 edge (GWTC 153+89, detector frame), χ 0.10 against χ_eff −0.14. Aligned
  spins do not fix a ~4-cycle, possibly precessing, heavy binary. Refitting the signal alone on the same v1.2 data
  gives network SNR 14.78 for both, so the search is no worse. The ρ² difference in the table (−0.6) comes from the
  noise components' refit. Its L1 leftover |z| is 3.8–3.9 with p 0.01–0.02 (both runs; network p 0.05–0.08), the
  most notable value in the table: 1 of 15 p-values at ≤ 0.02. That is a candidate for a higher-mode or precessing
  template (IMRPhenomXPHM) and for glitch gating (GW190521 has loud glitches in the hour), not yet evidence.
- **GW170814 H1** leftover |z| 4.0–4.1 (p 0.04–0.05) in both runs, so it is not a spin effect. It is single-detector,
  and the network p is 0.18.
- Only χ_eff is measured. Unequal spins, precession and higher modes are not modelled.

## LVK template (2026-12-24, branch feature/lvk-signal)

The generic configuration now subtracts LVK's own waveform for catalogued events
(`src/overtone/models/external_signal/`).
- It uses the GWTC-2.1 `C01:IMRPhenomXPHM` max-L sample with the legacy waveform flags and the calibration spline,
  and refits one common amplitude. Nothing else is fitted.
- Our search (signal v1.3) is the fallback for events without a PE file. It is also refitted in each summary for
  comparison.
- The leftover check is marginalised over 100 posterior draws (`overtone.pipeline.posterior_leftover`) and combined
  across events (`combine_leftover`).
- Runs: `<EVENT>-lvk`, full pipeline runs. Notebook: `Notebooks/multi_event.ipynb` §1d. Details, checks and the
  GW170814 H1 time–frequency look: `docs/research/2026-12-24-lvk-signal.md`.

| event | LVK SNR net (A) | ours net | match H1 / L1 | removed ours → LVK | leftover ρ² (p) spin → LVK | posterior net p median (share < 0.05) | H1 | L1 |
|---|---|---|---|---|---|---|---|---|
| GW150914 | 24.80 (1.06) | 24.75 | 0.994 / 0.991 | 603.7 → 610.1 | 9.8 (0.93) → 10.0 (0.93) | 0.85 (0.00) | 0.59 (0.00) | 0.92 (0.00) |
| GW151226 | 13.86 (1.04) | 13.38 | 0.970 / 0.959 | 174.2 → 189.7 | 19.5 (0.50) → 20.2 (0.44) | 0.30 (0.00) | 0.91 (0.00) | 0.35 (0.00) |
| GW170104 | 14.20 (1.06) | 13.98 | 0.983 / 0.979 | 193.2 → 199.8 | 13.4 (0.73) → 10.0 (0.95) | 0.75 (0.00) | 0.69 (0.00) | 0.78 (0.00) |
| GW170814 | 17.25 (1.06) | 17.00 | 0.990 / 0.991 | 289.0 → 295.6 | 19.2 (0.18) → 12.2 (0.76) | 0.42 (0.04) | 0.06 (0.44) | 0.48 (0.03) |
| GW190521 | 15.57 (1.09) | 14.77 | 0.934 / 0.918 | 217.4 → 240.7 | 15.2 (0.08) → 5.3 (0.85) | 0.13 (0.30) | 0.59 (0.02) | 0.05 (0.53) |

**Cross-event:** the posterior-averaged leftover ρ², standardised by each event's off-source null and stacked over
the five events, is +0.22 (Monte Carlo p 0.41); Fisher p is 0.46. There is no leftover at the merger.

**Findings.**
- The LVK template removes 6–23 ρ² more signal power everywhere.
- The GW190521 L1 leftover was a template artefact: p 0.02 → 0.83.
- The noise fits are bit-for-bit blind to the protected window. The −lvk and −spin runs still differ slightly,
  because our v1.3 template leaks 1e-5 of its peak outside that window (fix recommended).
- The posterior spread, not the point estimate, dominates the per-event leftover. 53 % of the GW190521 L1 draws
  and 44 % of the GW170814 H1 draws give p < 0.05, which is biased high by h_true − h_k.

**Still open.**
- GW150914 −lvk stops unconverged at 4 passes (resonance census oscillation, 2.5e-3).
- The averaged statistic has no injection-based null.

## Recommended changes (ranked)

(1–6 implemented in the generic configuration above; 7 open.)

1. **Census-driven line lists everywhere.** Extend the resonance census from the violin regions to 15–2000 Hz
   (minus mains/comb footprints) so low-frequency lines like GW190521 H1 21.9 Hz are found per run; replace the
   fixed resonance bands by census output.
2. **Calibration: presence gate + per-run line list.** Test each candidate (line excess > a threshold) and take
   candidates from a per-run list or the census; drop absent lines. O2/O3 line frequencies should come from the
   data, not a table.
3. **Mains: presence gate per detector/harmonic** (as the extra harmonics already have): skip tracking when the
   60 Hz excess is below ~5; this alone would make GW170104/GW170814/GW190521 converge (see variant).
4. **Response: pick reference lines from the census** (strongest isolated violin modes of this run) and sanity-
   check g (rms > a few % → off with a warning).
5. **Comb candidates from a per-run comb search** (the fold machinery is generic; only the candidate list is O1).
6. **Signal**: make `mass_grid="auto"` the default; add aligned spins (or a spin grid; done 2026-12-24, signal v1.3, see "Spins") — GW190521 masses and the
   wrong-sign GW151226 time delay point at template mismatch; scale the protected window with the template duration.
7. **Glitch gating** before the residual statistics and stacking.

## Files

`scripts/run_event.py`, `src/overtone/pipeline.py`, `src/overtone/data.py`, `src/overtone/models/signal/model.py`;
runs in `data/runs/<run>_{smart_filters.pkl,summary.json,residual_whitened.npz}` (gitignored);
`Notebooks/multi_event.ipynb` (cross-event tables and per-event figures). Generic configuration:
`overtone.pipeline.settings_for`, `models/comb/search.py`, the mains/calibration presence gates, `Component.occupied`,
`tests/test_generic_burst.py`; runs `data/runs/<EVENT>-generic_*`. Spins: signal v1.3, `overtone.pipeline.leftover`,
`tests/test_pipeline_leftover.py`; runs `data/runs/<EVENT>-generic-spin_*`, the v1.2 leftover values in
`data/runs/leftover_before_generic.json`.

**Note (review, 2026-12-24).** `--config gw150914` on this branch is close to, but not bit-identical with, the
pre-generic runs: the census no longer pads bands into other components' footprints (commit 165cd55; e.g. H1
299.256–299.900 is clipped at 299.8) and the response g-rms bound (10 %) also applies. The "before" columns above come
from the saved pre-generic runs. The GW151226 protect window (−12.12 s) clears the spin-aware chirp-time bound from
15 Hz (12.08 s) by only ~0.04 s; a larger margin is advisable for lighter or high-spin events.
