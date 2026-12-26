---
name: external_signal
stage: research
kind: signal
version: 1.3
---

# External signal model (LVK posterior sample)

## Source (physics)
The same compact-binary signal as the `signal` model, but taken from the LVK collaboration's own parameter
estimation instead of our search: the detector strain of one published posterior sample, with its precession,
higher modes and calibration. It is subtracted as given; the noise models are unaffected because they never see the
protected window.

## Model
The H1/L1 strain of one posterior sample of a PE data release, generated with the release's approximant and
settings. GWTC-2.1 (Zenodo 6513631, label `C01:IMRPhenomXPHM`, bilby 1.0.4, lalsimulation 2.4.0): IMRPhenomXPHM
with the legacy flags PrecVersion 223, HM release 122019, FinalSpinMod 3 (today's defaults are 3 % off for
GW190521; these match within 0.1 %).
- Spins from `SimInspiralTransformPrecessingNewInitialConditions` at the release's f_ref (20 Hz; GW190521 10 Hz),
  `ChooseFDWaveform`, the detector projection F₊h₊ + F×h× shifted by exp(−2πif(t_geo + delay − t_start)).
- The sample's calibration spline (cubic in log f over its 10 nodes, (1 + δA)(2 + iδφ)/(2 − iδφ)) is applied.
- Generated from 15 Hz (sin² taper over 15–18 Hz) on a power-of-two chunk of ≥ 64 s holding the protected window,
  then tapered over 0.25 s at the protected window's edges and **zero outside it** (< 0.1 % of the energy is lost
  for the five events).
- **One common amplitude refit**, A = Σᵢ Re⟨dᵢ,hᵢ⟩ / Σᵢ⟨hᵢ,hᵢ⟩ over the detectors, every pass, on the signal PSD
  (`amplitude` "common"; None: A = 1). Why: the "max-L" sample maximises the distance- and time-marginalised
  likelihood, so its distance is a conditional draw; on our data A = 1.04–1.09. Nothing else is fitted: no
  per-detector amplitude, phase or time.

## Parameters
Settings: the signal model's (`f_lower` 20 Hz for the matched filter, `window`, `psd_span`, `max_delay`,
`approximant` IMRPhenomD for the peak time and the leftover family) plus `event` (catalogue name; None: the event's
name), `release` "auto" (GWTC-4.0 for O4a events, GPS ≥ 1368975618, v1.2; GWTC-3 for O3b events, GPS ≥ 1256655618, else GWTC-2.1; v1.1) or a release name, `sample` "maxL" (largest `log_likelihood`) or a row index, `calibrate` True,
`amplitude` "common", `f_min` 15 Hz, `taper` (15, 18) Hz, `samples` (tests only: a structured array and metadata).

State per detector: `ExternalSignalState`, a `SignalState` with the sample's detector-frame `m1`, `m2` and `chi` =
χ_eff (the leftover check's template family is built about them), `snr` = ⟨h,d⟩/|h| at the sample's own time and
phase (no maximisation), `t_peak` = the sample's arrival time at the detector (geocent_time + its delay, so H1 − L1 is the sample's
sky delay) plus one common offset, the shift maximising the network |z|² of the aligned-spin IMRPhenomD (m1, m2,
χ_eff) filter on the noise-free waveforms (the signal model's merger-time convention; XPHM's origin is ~3.5 ms
earlier; per-detector argmax |z| picked a neighbouring cycle in GW151226 H1), the scaled `waveform`, `psd`; plus `sample`, `amplitude`, `sigma` (|h| unscaled), `removed`
(2A Re⟨d,h⟩ − A²|h|², the residual energy taken away), `lost`, and `provenance` (release, file, label, approximant,
f_ref, sample, log-likelihood).

## Data
PE files are fetched once from the release's Zenodo record into `data/pe/` (gitignored) by
`external_signal.pe` and read with h5py; the event → file id mapping is `overtone.data.PE_FILES`. The pipeline's
generic configuration uses this model for every event with a PE file and falls back to the `signal` search
otherwise (`overtone.pipeline.signal_choice`).

**GWTC-4.0 (v1.2).** Zenodo 17602505 (the 2026-05 rerun files, version 38214bd95_724). The analysis is the first
present of `C00:IMRPhenomXPHM-SpinTaylor`, `C00:IMRPhenomXPHM` (`Release.labels`); SEOBNRv5PHM, NRSur7dq4 and the
Mixed sets are not used (lalsimulation's ChooseFDWaveform cannot generate them here). The waveform flags are read
from the analysis' `meta_data/approximant_flags` (`Release.waveform` None; O4a: PhenomXPrecVersion 320,
PhenomXHMReleaseVersion 122022, PhenomXPFinalSpinMod 2) and inserted by name. The waveform is generated from the
release's start frequency `f_start` when it lies below `f_min` (GWTC-4.0: 13.33 Hz; the SpinTaylor precession
depends on it: GW230904_051013's H1 waveform changes by overlap 0.975, 0.68 rad between 13.33 and 15 Hz); the taper
is unchanged. **v1.3: the analysis' frequency grid.** When the waveform starts at the release's own start
frequency (f_min ≥ `f_start`, else `f_low`) and the file gives the analysis `duration`, it is generated on the
analysis' grid df = 1/duration, as bilby did, and moved to the chunk's grid by placing its time series over the
analysis window [−(duration − post), post) about the merger (`post` = the config's post-trigger-duration, default
2 s) and zero-padding (`waveform.regrid`; values at the common frequencies unchanged). Why: IMRPhenomXPHM-SpinTaylor
starts its backward spin integration at a frequency set by df (6.07 / 6.12 / 6.14 Hz for df = 1/16, 1/32, 1/64), and
GW230904_051013's max-L sample (q = 0.36, a₂ = 0.96 in-plane) depends on it strongly: overlap 0.82, 1.2 rad between
1/32 and 1/64 Hz; it came out with A = −0.09 on the old grid, 0.96 now. All other O4a events change by overlap
≥ 0.9998. GWTC-2.1 / GWTC-3 start at 15 Hz (below their 20 Hz) and keep the chunk's grid; their PrecVersion 223
waveforms do not depend on df (overlap 1 − 2e-6). Check: the max-L sample's H1
optimal SNR with the file's PSD is reproduced to 1e-3 (GW240109: 10.172 / 10.172; legacy flags give 10.06).
**Slim files.** Files downloaded from v1.2 on are reduced to the chosen analysis (`pe.slim`: posterior samples,
meta data, config; ~15–30 MB instead of 60–300 MB) and stored as `<file stem>.slim.h5`; a full file already on
disk is preferred.

## Fitting method
`fit_event` only. The PSD is the signal model's (`_psd`, once per run, reused from `previous`). The waveform is
generated once per run and detector (cached); each pass only refits the common amplitude.

## Evidence
`docs/research/2026-12-24-lvktemplate.md` (conventions checked: ι, the stored optimal SNRs up to bilby's Tukey
factor, zero-lag peak on our data |Δt| ≤ 0.7 ms and phase ≤ 0.11 rad, legacy flags) and
`docs/research/2026-12-23-multi-event.md` ("LVK template"). Tests: synthetic injection of a precessing sample
(amplitude recovery, zero outside the protected window, peak time, sample choice).

## References
GWTC-2.1 PE data release, Zenodo 6513631; GWTC-4.0 PE data release, Zenodo 17602505; GWTC-3 PE data release, Zenodo 8177023 (v2 files; same bilby 1.0.4
generator, label C01:IMRPhenomXPHM, legacy flags assumed for its lalsimulation of the time); bilby 1.0.4 / bilby_pipe 1.0.2 waveform conventions; LALSimulation
IMRPhenomXPHM (Pratten et al. 2021).
