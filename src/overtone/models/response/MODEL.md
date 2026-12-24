---
name: response
stage: research
kind: noise
version: 1.1
---

# Response model

## Source (physics)
The DARM sensing gain (optical gain, κ_C-like) wobbles by a few tenths of a percent on time scales of seconds
to minutes. Every displacement-coupled signal is modulated by the same fractional change g(t), filtered by the
loop: a signal at frequency f moves by g(t)/(1 + G(f)). Above ~200 Hz that coupling is 1; near the unity-gain
frequency (calibration lines at ~35 Hz) it is complex with |c| ≈ 1. On GW150914 the O1 calibration lines see
exactly this coupling (UGF 39 Hz H1, 51 Hz L1), and in L1 the shot-noise floor (600–1400 Hz) is *not*
modulated while the lines, Pcal and the 80–300 Hz floor are (`docs/research/2026-12-24-gain-track.md` §1–3).

Because the sensing noise is not modulated, a strain-level correction data/(1 + g) would imprint −g onto the
shot noise. The model therefore makes no correction of its own: its template is zero, and line models that
declare `requires = ("response",)` multiply their own templates by (1 + c·g(t)).

## Model
g(t) per detector, on a uniform grid of step 1/(2·halfwidth) (1 s), low-passed (H1 0.03 Hz, L1 0.12 Hz).
Measured where every reference line's baseband kernel avoids the segment ends and the faded protected window;
linearly in-painted elsewhere. Fixed per run: estimated once, in the first pass, on the partial residual it
receives (the raw data if it comes first in the component list, which it should: the line models need it).

## Parameters
Settings: `reference_lines` (per ifo, the default candidates: H1 991.75, 995.65, 998.81, 1472.45, 1484.08;
L1 499.60, 503.11, 1012.25, 1014.73, 1017.81 Hz), `candidate_lines` (per ifo, further violin modes, e.g. from
the O1 census), `n_reference` 5, `lowpass_hz` {H1: 0.03, L1: 0.12}, `halfwidth` 0.5 Hz, `envelope_order` 6,
`max_neighbours` 4, `fade` 0.5 s, `min_line_snr` 20. `reference_lines`, `candidate_lines`, `lowpass_hz` and
`halfwidth` may be a per-ifo dict or a single value; a per-ifo `lowpass_hz` or `halfwidth` without an entry
for the detector is a ValueError.

v1.1: `reference_lines` may be "census" (per ifo or for all): the candidates are then the `census_candidates` (20)
strongest bands of the resonance census (`resonance/census.py`, default alpha) of this segment in the test-mass
violin regions 480–530, 950–1060 and 1440–1560 Hz, each at the largest bin of the full-segment Hann spectrum inside
the band; the selection below (peak SNR, isolation, the 5 strongest) is unchanged. No run's violin frequencies
are assumed (O3 violins moved, e.g. H1 998.06, 1000.44 Hz). `max_g_rms` (0.10): a g whose rms over its measured
samples exceeds it is unphysical (the detector gain wobbles by < 1 %; GW170104 L1 with the O1 lines gave 277 %):
warning, g ≡ 0, `lines = ()`. The per-ifo `lowpass_hz` stays a GW150914 choice.

State (`ResponseState`, per detector): `t` (s from segment start), `g`, `measured` (bool), `lines` (refined
frequencies used), `inpaint_rms`, `g_merger` (g at `event.gps`), `g_merger_err` (= `inpaint_rms`),
`lowpass_hz`. `footprint` is empty.

## Fitting method
1. Protected samples are zeroed with a 0.5 s raised-cosine fade (`overtone.dsp.fade_gaps`); nothing downstream
   sees them, so a burst inside the window leaves the state bit-identical.
2. **Line selection, per event** (violin amplitudes vary by up to 1e5 between events, O1 census): each
   candidate's frequency is refined to the peak of the Hann power spectrum within ±0.01 Hz (parabolic
   interpolation between bins). Its **peak SNR** is the power of its strongest bin (±1 bin of the refined
   frequency) divided by the median power of the bins within ±0.5 Hz, excluding ±0.05 Hz around the line.
   Lines with peak SNR < `min_line_snr` are dropped; one warning names the dropped `reference_lines` (weak
   `candidate_lines` are skipped silently: the census lists many modes absent in a given hour). A line is *isolated* if no
   bin in its band (±halfwidth, outside ±0.02 Hz) is at least as strong. The `n_reference` isolated lines with
   the highest peak SNR are used.
   The peak SNR, the isolation test and the neighbour search use the Hann spectrum of the **longest stretch
   without faded samples** (resolution 1/that length), not the whole segment: a hole in the data spreads every
   strong line over ~1/(hole length), which would otherwise raise the "noise floor" ~100× and pass for
   neighbour lines (on a synthetic 512 s test this cut the g correlation from 0.96 to 0.92). The line and
   neighbour frequencies themselves are refined on the full-segment spectrum (resolution 1/T).
3. **Complex baseband** of each line: rfft bins within ±halfwidth (mask flat to halfwidth/2, cos² taper to
   0), sampled at 1/(2·halfwidth).
4. **Joint fit** on measured samples (kernel pad = 3/halfwidth + 1 s from the ends and from any faded sample): a
   complex Legendre-6 envelope for the line plus up to `max_neighbours` neighbouring lines inside the band
   (offset > 0.02 Hz from the line and from each other, checked again after the frequency interpolation; power
   > 1e-4 of the line), each with a Legendre-2 envelope at its own interpolated frequency. The search skips ±4
   bins of the clean-stretch spectrum around the line (the Hann main lobe and first sidelobes), which reach
   beyond 0.02 Hz when the clean stretch is shorter than 200 s; otherwise a sidelobe fitted as a ~0.01 Hz
   "neighbour" absorbs the ~0.01 Hz part of g. m = Re[(z − neighbours)/envelope] − 1.
5. g = mean of m over lines; linearly in-painted where not measured; low-passed (zero-phase FFT, flat to
   `lowpass_hz`, cos² taper to 0 at 1.5×, reflect-padded); in-painted again from the low-passed measured samples.
6. `inpaint_rms`: rms error of the same linear in-painting over ≥ 10 fake gaps (evenly spaced, at least
   one per gap length of measured data) placed in measured stretches. The gap length is that of the unmeasured
   run containing the merger (or else the longest interior unmeasured run). `g_merger` = g at `event.gps`
   (with `fit(segment)` alone: the centre of the first protected interval), `g_merger_err` = `inpaint_rms`.
   If the measured stretches leave room for fewer than 10 fake gaps, `inpaint_rms` is nan, with a warning.
7. No usable line (or no measured sample): g ≡ 0, `lines = ()`, `inpaint_rms = nan`, one warning. The same when
   g fails the `max_g_rms` sanity check (v1.1).

With `reference_lines="census"` the census runs on the faded data and uses only Welch segments with no faded sample:
the census and the selected lines are bit-identical under a x1000 burst in the window (tested).

g is defined relative to each line's own Legendre-6 envelope: the part of the true gain change that a
6th-order polynomial explains over the segment is absorbed into the envelopes and not seen.

## Evidence
- Synthetic (tests): five L1 lines at the real lines' per-line noise (A/σ = 3.5–5), g of 0.5 % rms in
  0.005–0.1 Hz, seeds 0–5: correlation 0.96–0.97, rms error 0.11–0.14 % against an expected noise of 0.12 %;
  with one line missing 0.95–0.97, 0.12–0.15 %. A ×1000 burst in a 5 s protected window leaves the state
  bit-identical.
- GW150914, 3840 s, protected −4…+1 s: all five default lines used in both detectors; g rms on measured samples
  0.34 % (H1) / 0.69 % (L1) (research: ~0.3 % / ~0.8 %); in-paint rms 0.15 % / 0.71 % (research: 0.12 % /
  0.76 %). `g_merger` −0.09 % (H1) / −0.19 % (L1); the research prototype had +0.05 ± 0.12 % / −0.66 ± 0.76 % (it
  used violins after the mains/calibration templates and 2 s sampling in H1).

## Known limits
- **H1 is less clean** (research §2–3): its slow modulation (2–10 mHz) also scales the noise floor, its fast
  modulation (10–250 mHz) is not seen at the 35 Hz calibration lines, the 300–480 Hz floor couples ~3×, and the
  mains couplings change sign. None of this is modelled; do not apply g to H1 mains.
- **In-paint error at the merger**: 0.12 % (H1) and 0.76 % (L1) rms in the research (0.15 % / 0.71 % here). The
  fast L1 part is not predictable across the protected window; g at the merger is a diagnostic, and the signal
  is not modulated by default.
- One hour of one event; the violins define g ("coupling 1" means "like the violins").

## References
`research/README.md`; `docs/research/2026-12-24-gain-track.md` (§1 estimation, §4 framework design, §5
prototype); `docs/research/2026-12-24-o1-census.md` (why reference lines are chosen per event).
