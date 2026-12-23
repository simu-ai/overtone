# Response component: the detector-gain wobble as a shared modulation

Status: draft, awaiting approval
Research behind it: docs/research/2026-12-24-gain-track.md (prototype code in docs/research/gain-track/code/)

## Intent

Every line that enters the detector as mirror displacement (calibration lines, violin modes, some mains
harmonics) carries the same small multiplicative wobble g(t): a fluctuation of the sensing gain (κ_C-like),
0.3 % rms in H1 and ~0.8 % rms in L1, on timescales from ~2 s to minutes. A line model that ignores it leaves
3–8× more residual power around its line than one that includes it. We want line models to share one
estimate of g(t), without breaking the framework's additive decomposition or its signal-safety rule.

## Goals

- One `response` component per run that estimates g(t) per detector from the data's own strong lines,
  using only unprotected samples, in-painted across the protected window.
- Line components can declare that they use it and multiply their template by (1 + c·g(t)), with c a
  per-line coupling (c = 1 for lines above ~200 Hz; fitted complex c for the ~35 Hz calibration lines and per
  mains harmonic, because there the control loop changes how the wobble shows up).
- The decomposition stays exactly additive: data = Σ templates + residual; `Decomposition.save/load`
  keeps working (templates are recomputed from states).
- Complete the calibration model with the two missing lines (H1 37.3 Hz, L1 33.7 Hz) at the same time,
  since it is the first gain-aware component.

## Non-goals

- Correcting the strain itself (dividing by 1 + g). Wrong for this data: the L1 shot-noise floor is not
  modulated, so a strain-level correction would create a modulation there. That is a calibration-pipeline job.
- Applying g to the signal template by default. The effect on GW150914 is ≤ 0.1 in SNR and in L1 g is not
  predictable at the merger (±0.76 %). We record g at the merger as a diagnostic instead.
- Explaining the open H1 anomalies (noise floor following slow g; 300–480 Hz floor coupling ~3). They stay
  research questions; the O1 census will show whether they recur.
- A violin-mode model. It will be the biggest user of g, but it is a separate piece of work (next after combs).

## Anti-goals

- Any protected (merger-window) sample influencing g, or any line template, in any way. Proven by the
  hard-edged-burst test: the burst must leave g and every gain-aware template bit-identical.
- Components reaching into other components' templates (breaks backfitting's "each fits its partial
  residual" contract).

## Approaches considered

| | How | Verdict |
|---|---|---|
| a. Strain-level correction | divide data by (1 + g ⊛ loop response) before the additive models | Rejected: modulates L1 shot noise, needs a loop model, rescales the signal in the window by an in-painted g |
| b. "Gain" component with template g·Σ(other line templates) | stays additive, but needs other components' templates inside its fit | Rejected: breaks the partial-residual contract, couples components in the loop |
| **c. Per-template modulation input** (chosen) | `response` estimates g; line components declare `requires=("response",)`, receive its state, and modulate their own templates | Additive, no cross-template coupling, two small driver changes |

## Design (approach c)

**Response component** (`models/response/`, kind `noise`, stage `research`)
- State per detector: g(t) on a coarse grid (1–2 s), its posterior std, g at the merger ± in-paint error,
  the lines it was estimated from, low-pass corner.
- Estimator: the research prototype (`gproto.estimate_g`): complex baseband of a fixed list of isolated strong
  lines (L1 499.60, 503.11, 1012.25, 1014.73, 1017.81 Hz; H1 991.75, 995.65, 998.81, 1472.45, 1484.08 Hz),
  a smooth envelope per line plus its close neighbours, m = Re[z/envelope] − 1 averaged over lines; samples
  whose kernel touches the faded protected window are dropped; g in-painted linearly across the window and
  low-passed (0.12 Hz L1, 0.03 Hz H1).
- Template: zero. It subtracts nothing; it only informs others.
- What is fixed and what is fitted: the mechanism (the detector's optics and control loop) is the same
  system throughout, so the per-line couplings c are physical constants — shared settings, calibrated across
  segments and events. The wobble g(t) itself is not static (it is the time-varying optical gain), so it is
  per-segment state.
- Estimated once per run, on the raw data, and then held fixed during backfitting (like the signal's masses
  and PSD). It is listed first, so in pass 0 its partial residual is the raw data; later passes return
  `previous` unchanged. Reason: once a violin model exists, the partial residual no longer contains the violin
  lines g is measured from. When the violin model is built, g moves into a joint estimate with the violin
  envelopes (re-estimated every pass); that is the violin model's design, not this one's.
- Line list per detector is a setting; recalibrated per event when the census shows mode frequencies move.

**Component interface** (`core/component.py`)
- New class attribute `requires: tuple[str, ...] = ()`.
- `fit` / `fit_event` gain an optional `context: dict[str, dict[str, state]] | None = None`: the states of
  the required components. Components copy what they need into their own state, so `template(state, segment)`
  keeps its signature and `Decomposition.load` needs no change.

**Driver** (`core/driver.py`)
- Validate that every required component is present and earlier in the list (clear error otherwise).
- Pass `context={name: states[name] for name in c.requires}` to `fit_event`.
- Nothing else changes; convergence and history as now.

**Shared-cause test per line (the gate)**
A line is only modulated by g if the data show it shares the wobble. Per line: fit the complex coupling c by
least squares on unprotected samples; test it against a null built by circularly time-shifting g (shifts of
≥ 5 min, which keep g's own autocorrelation but break any real link), and require a positive blocked
cross-validated gain (held-out stretches, like the mains-harmonics gate). Lines that pass get their fitted c;
lines that fail get c = 0 and are modelled as before. The test result (c, its p-value, CV gain) goes in the
state and the notebook table. The research already shows the test discriminates: L1 180 Hz couples
(c ≈ 1.3), L1 60 Hz does not (enters at the readout).

**Calibration v1.2** (first user)
- Template per line: Re[A·(1 + c·g_lp(t))·e^{2πift}], with c from the gate, fitted against g low-passed
  to ≤ 0.016 Hz (fitting against the fast g shrinks c through errors-in-variables, seen in the research).
- Adds H1 37.3 Hz and L1 33.7 Hz; whether they are gain-modulated is decided by the gate, not assumed.
- Works unchanged (c = 0) when no response component is in the run.

**Mains** (follow-up, not in this deliverable): per-harmonic c_n (≈1.3 at L1 180 Hz, ≈0 at L1 60 Hz, none
needed in H1). Left out to keep this change small; it can reuse the same hook.

**Signal**: unchanged. `report()` gains a line with g(t_merger) ± in-paint error per detector.

## Testing

- Synthetic: lines with a known injected g(t) → estimate recovers g (correlation, rms error with a derived
  bound); hard-edged burst in the protected window → g and gain-aware calibration template bit-identical.
- Driver: `requires` ordering error; context delivered; additive decomposition and save/load round-trip.
- Calibration: c recovered on synthetic data; c = 0 path identical to v1.1 behaviour.
- Real data (notebook): violin/calibration residual before/after, g figure, g at merger.

## Left to the builder

Grid spacing of g, the exact low-pass, envelope order (the research used Legendre-6), how neighbours are
chosen, error estimates; as long as the tests above hold and the numbers in the notebook are reproduced
within noise.

## Decisions (from review with the user)

1. g(t) is per-segment state, estimated once per run from raw data and held fixed during backfitting; the
   couplings c are shared physical constants. Joint, per-pass estimation comes with the violin model.
2. No line is assumed to share the wobble: a per-line shared-cause test (time-shift null + cross-validation)
   decides, including for the two new calibration lines, which are bundled with this change.
