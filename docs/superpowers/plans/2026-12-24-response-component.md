# Response Component Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `response` component that estimates the detector-gain wobble g(t) per detector, a `requires`/context hook so line models can use it, a per-line shared-cause gate, and a gain-aware calibration model with the two missing calibration lines.

**Architecture:** `response` fits once per run on the raw data (it is listed first, so its pass-0 partial residual is the raw data) and has a zero template. Components declare `requires`; the driver checks order and passes the required components' states as `context`. Calibration copies the low-passed g into its own state, decides per line with a gate (time-shift null + blocked cross-validation) whether the line shares the wobble, and multiplies its template by (1 + c·g). The decomposition stays additive.

**Tech Stack:** Python 3.12, numpy, scipy, pytest (`uv run pytest`), jupyter nbconvert.

**Spec:** `docs/superpowers/specs/2026-12-24-response-component-design.md` (approved). Research and reference prototype: `docs/research/2026-12-24-gain-track.md`, `docs/research/gain-track/code/gproto.py` (`estimate_g`).

## Global Constraints

- No component may use protected (merger-window) samples: zero them with the 0.5 s fade (`overtone.dsp.fade_gaps`) before any filtering; a hard-edged burst inside the protected window must leave g and every gain-aware template bit-identical (`np.testing.assert_array_equal`).
- Models are self-contained: a model imports only from `overtone.core`, `overtone.dsp` and `overtone.modulation` — never from another model. Calibration receives the response state through `context` and reads its attributes; it does not import `overtone.models.response`.
- The decomposition stays additive (data = Σ templates + residual); `Decomposition.save/load` must round-trip (states are pickled, templates recomputed with `template(state, segment)`).
- Statistical test thresholds are derived (bound stated in a comment) and tests do not depend on a hand-picked seed (parametrize over ≥ 3 seeds).
- Reference lines (Hz): H1 991.75, 995.65, 998.81, 1472.45, 1484.08; L1 499.60, 503.11, 1012.25, 1014.73, 1017.81.
- Low-pass of g: H1 0.03 Hz, L1 0.12 Hz. Couplings are fitted against g low-passed to ≤ 0.016 Hz.
- Calibration frequencies: H1 35.9, 36.7, 37.3, 331.9, 1083.7 Hz; L1 33.7, 34.7, 35.3, 331.3, 1083.1 Hz.
- New models start at stage `research`. Versions: response "1.0", calibration "1.1" (the spec's "Calibration v1.2" label refers to this change).
- Commit trailers: `Co-Authored-By: <model that wrote the commit> <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_01VjRgNqFXJq8VDwtTBFf38t`. Branch `research/line-models`; never push.

## Review Focus

1. A reference violin line that is missing or moved (other events, see the O1 census) → response drops it, records which lines it used, warns; with no usable line g ≡ 0 and calibration's gate fails cleanly (c = 0). Test in Task 3.
2. A long protected window (30 s) or one near a segment end → in-painting and its error estimate stay finite. Test in Task 3.
3. A segment too short for the ≥ 300 s time-shift null (e.g. the 64 s synthetic segments other tests use) → the gate returns `passed=False` with a reason, no exception. Test in Task 2.
4. A gain-aware calibration in a `refine` run without `response` → a clear `ValueError` naming the fix (add `response` first, or `gain_aware=False`). Test in Task 4.
5. A saved run with response + gain-aware calibration → `Decomposition.load(...).residual(ifo)` bit-equal to the original. Test in Task 4.

---

### Task 1: `requires` and `context` in the component interface and driver

**Files:**
- Modify: `src/overtone/core/component.py`, `src/overtone/core/driver.py`
- Modify: `src/overtone/models/_template/model.py` (document the hook in comments), `docs/CONTRIBUTING.md` (one paragraph)
- Test: `tests/core/test_driver.py`

**Interfaces:**
- Produces: `Component.requires: ClassVar[tuple[str, ...]] = ()`, overridable as a property; `Component.fit(segment, previous=None, context=None)` where `context` is `{required_name: state_for_this_ifo}`; `Component.fit_event(event, previous=None, context=None)` where `context` is `{required_name: {ifo: state}}` and the base implementation slices it per ifo. The driver calls `fit_event(..., context=...)` only for components with non-empty `requires`, so existing `fit_event` overrides (signal) keep working unchanged.

- [ ] **Step 1: Write failing tests** in `tests/core/test_driver.py` with toy components: `Needs` (`requires = ("tone",)`, records the context it receives, template zeros) and the existing toy `Tone`.
  - `test_requires_missing_raises`: `refine(event, [Needs()])` raises `ValueError` whose message contains `"tone"`.
  - `test_requires_order_raises`: `refine(event, [Needs(), Tone()])` raises `ValueError` mentioning both names and "earlier".
  - `test_context_delivered`: `refine(event, [Tone(), Needs()], max_passes=2)`; in every pass `Needs` received `context == {"tone": states["tone"][ifo]}` for each ifo (the state object of the same pass).
  - `test_no_requires_unchanged`: a run without `requires` gives bit-identical templates to before (compare with a stored run of the same toy setup in the test).
- [ ] **Step 2: Run** `uv run pytest tests/core/test_driver.py -q` — the four new tests fail.
- [ ] **Step 3: Implement** the attribute, the `context` parameters and, in `refine`, a validation pass before fitting plus `context={r: states[r] for r in c.requires}`.
- [ ] **Step 4: Run** `uv run pytest -q` — all pass.
- [ ] **Step 5: Commit** `feat(core): components declare requires; driver passes their states as context`.

### Task 2: the shared-cause gate (`overtone/modulation.py`)

**Files:**
- Create: `src/overtone/modulation.py`
- Test: `tests/test_modulation.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class GateResult: coupling: complex; p_value: float; cv_gain: float; passed: bool; reason: str = ""`
  - `coupling_gate(t: np.ndarray, z: np.ndarray, g: np.ndarray, ok: np.ndarray, envelope_order: int = 2, min_shift: float = 300.0, n_shifts: int = 200, n_folds: int = 5, block: float = 16.0, alpha: float = 0.01) -> GateResult`
    - `t` sample times (s), `z` complex baseband of one line on that grid, `g` the (low-passed) wobble on the same grid, `ok` usable samples.
    - Model: z ≈ a(t)·(1 + c·g(t)), a(t) a complex Legendre polynomial of `envelope_order`. Fit a and c jointly by linear least squares (columns: Legendre basis, Legendre basis × g).
    - Statistic: reduction in residual sum of squares from adding c. Null: the same statistic with g circularly shifted by `n_shifts` shifts drawn uniformly from [min_shift, T − min_shift] (fixed `np.random.default_rng(0)`); `p_value = (1 + #null ≥ stat) / (1 + n_shifts)`.
    - CV: time blocks of `block` s assigned to `n_folds` folds by a fixed permutation; `cv_gain` = held-out SSE without c minus with c, divided by held-out SSE without c.
    - `passed = p_value < alpha and cv_gain > 0`. If T < 2·`min_shift` + `block`: `GateResult(0j, 1.0, 0.0, False, "segment too short for the time-shift null")`.

- [ ] **Step 1: Write failing tests** (parametrized over seeds 0, 1, 2; 1200 s at 4 Hz):
  - `test_coupled_line_passes`: z = A(1 + 1.0·g) + complex noise, g a band-limited random wobble of 0.5 % rms (< 0.05 Hz), line SNR such that the expected statistic is ≫ the null (state the arithmetic in a comment) → `passed`, `abs(coupling − 1) < 0.2`.
  - `test_uncoupled_line_fails`: same with c = 0 → `not passed`; and over 20 seeds the false-pass count is ≤ 2 (Binomial(20, 0.01) bound, comment).
  - `test_complex_coupling_recovered`: c = 0.9·e^{i·1.2} → angle within 0.2 rad.
  - `test_short_segment`: 64 s → `passed is False`, reason contains "too short", no exception.
  - `test_ok_mask_respected`: a huge burst in samples with `ok=False` leaves the result identical.
- [ ] **Step 2: Run** `uv run pytest tests/test_modulation.py -q` — fails (module missing).
- [ ] **Step 3: Implement** `coupling_gate` in `src/overtone/modulation.py` (vectorise the null: precompute the Legendre columns once, shift only g).
- [ ] **Step 4: Run** `uv run pytest -q` — all pass.
- [ ] **Step 5: Commit** `feat: shared-cause gate for line couplings to a common modulation`.

### Task 3: the `response` model

**Files:**
- Create: `src/overtone/models/response/{__init__.py, model.py, MODEL.md, research/README.md, tests/test_model.py}` (layout as `models/_template`)
- Modify: `tests/core/test_registry.py` if it lists the expected models

**Interfaces:**
- Consumes: `overtone.dsp.fade_gaps`, `overtone.dsp.baseband` (or an equivalent local FFT baseband, as in `gproto.py`).
- Produces:
  - `@dataclass class ResponseState: t: np.ndarray` (grid, s from segment start, step `1/(2·halfwidth)`), `g: np.ndarray` (low-passed, in-painted), `measured: np.ndarray` (bool, False where in-painted), `lines: tuple[float, ...]` (refined frequencies actually used), `inpaint_rms: float`, `g_merger: float`, `g_merger_err: float`, `lowpass_hz: float`.
  - `ResponseComponent`: `name = "response"`, `version = "1.0"`, `kind = "noise"`, `requires = ()`, template = zeros, `footprint(ifo) = Footprint(bands=())`.
  - Settings: `reference_lines` (Global Constraints values; the default candidates), `candidate_lines` (optional per-ifo list of further violin modes, e.g. from docs/research/o1-census/), `n_reference = 5` (use the strongest isolated `n_reference` lines of the candidates in this hour, since violin amplitudes vary by up to 1e5 between events — O1 census), `lowpass_hz = {"H1": 0.03, "L1": 0.12}`, `halfwidth = 0.5` (Hz; 1 s grid), `envelope_order = 6`, `max_neighbours = 4`, `fade = 0.5`, `min_line_snr = 20.0`.
  - `fit_event(event, previous=None, context=None)`: if `previous` is not None return it unchanged (fixed per run). Otherwise per ifo: the estimator of `gproto.estimate_g` — fade the protected samples; refine each reference frequency within ±0.01 Hz; drop a line (with `warnings.warn` naming it) whose peak SNR is below `min_line_snr`; complex baseband; joint fit of a Legendre-`envelope_order` envelope plus up to `max_neighbours` neighbouring lines (offset > 0.02 Hz, power > 1e-4 of the line) on samples whose kernel (pad = 3/halfwidth + 1 s) avoids the segment ends and the faded window; m = Re[(z − neighbours)/envelope] − 1 averaged over lines; low-pass; in-paint linearly where not measured. `inpaint_rms`: rms error of the same in-painting over ≥ 10 fake gaps of the protected-gap length placed in measured stretches. `g_merger` = g at `event.gps`, `g_merger_err = inpaint_rms`. No usable line → g ≡ 0, `lines = ()`, `inpaint_rms = nan`, one warning.

- [ ] **Step 1: Write failing tests** (synthetic 512 s at 4096 Hz with the five reference lines of one detector, amplitudes giving line SNR ~ the real data's, white noise, a known g_true of 0.5 % rms band-limited below the low-pass; seeds 0, 1, 2):
  - `test_recovers_injected_gain`: corr(g_est, g_true) on measured samples > 0.9 and rms error < the bound derived in a comment from line SNR and number of lines.
  - `test_protected_window_bit_identical`: a hard-edged ×1000 burst inside a 5 s protected window → `assert_array_equal` on `g` and on the whole state's arrays.
  - `test_long_window_finite`: a 30 s protected window, and one 20 s from the segment end → all fields finite, `measured` False across the window.
  - `test_selects_strong_lines_per_event`: candidates include two absent lines and five present ones → the five present ones are used.
  - `test_missing_reference_line`: one reference line absent from the data → it is not in `state.lines`, a warning is raised, the estimate still meets the recovery bound with the other lines; all lines absent → g ≡ 0, `lines == ()`.
  - `test_fixed_per_run`: `fit_event(event, previous=state)` returns the same object.
  - `test_template_zero`: template is zeros of length `segment.n`.
- [ ] **Step 2: Run** `uv run pytest src/overtone/models/response -q` — fails.
- [ ] **Step 3: Implement** `model.py`; `MODEL.md` (front matter `stage: research`; physics: sensing-gain/κ_C wobble, coupling 1/(1+G) near 35 Hz, L1 shot noise not modulated, so no strain-level correction; method; known limits: H1 anomalies, in-paint error at the merger 0.12 % H1 / 0.76 % L1 from the research); `research/README.md` pointing to `docs/research/2026-12-24-gain-track.md`.
- [ ] **Step 4: Run** `uv run pytest -q` — all pass, including the registry test.
- [ ] **Step 5: Commit** `feat(models): response component — common detector-gain wobble, fixed per run`.

### Task 4: gain-aware calibration with the two missing lines

**Files:**
- Modify: `src/overtone/models/calibration/{model.py, MODEL.md}`
- Test: `src/overtone/models/calibration/tests/test_model.py`, `tests/core/test_driver.py` (round trip)

**Interfaces:**
- Consumes: `Component.requires`/`context` (Task 1), `coupling_gate`, `GateResult` (Task 2), the `ResponseState` attributes `t`, `g` (Task 3; read via `context["response"]`, no import).
- Produces:
  - `@dataclass class CalibrationLine: frequency: float; amplitude: complex; coupling: complex = 0j; gate: GateResult | None = None`
  - `@dataclass class CalibrationState: lines: list[CalibrationLine]; gain_t: np.ndarray | None = None; gain_g: np.ndarray | None = None` (the low-passed ≤ 0.016 Hz g on its grid; a copy, so `template` is self-contained).
  - `CalibrationComponent.version = "1.1"`; setting `gain_aware = True`; `requires` property returns `("response",)` if `gain_aware` else `()`; frequencies per Global Constraints.
  - `fit(segment, previous=None, context=None)`: as now (frequency search and amplitude on unprotected samples, untapered interior) and, when `context` holds the response state: low-pass g to 0.016 Hz, gate each line with `coupling_gate` on the line's decimated baseband (the 4w Hz grid used for the frequency search) against g interpolated to that grid; lines that pass get `coupling = gate.coupling` and their amplitude refitted jointly with the modulated basis; others keep `coupling = 0j`. Without context: `coupling = 0j`, `gate = None`, `gain_* = None`.
  - `template`: Σ Re[A·(1 + c·g(t))·e^{2πift}] with g interpolated from `gain_t, gain_g` (cubic, held constant outside), the c = 0 terms exactly as v1.0.

- [ ] **Step 1: Write failing tests:**
  - `test_new_lines_fitted`: synthetic segment containing a 37.3 Hz line (H1) and a 33.7 Hz line (L1) → found within the existing frequency tolerance.
  - `test_without_context_matches_v10`: with `context=None`, templates for the original four lines equal the v1.0 algorithm's (keep a copy of the v1.0 fit routine in the test or compare against stored values).
  - `test_gain_modulated_line`: a 331.9 Hz line multiplied by (1 + g_true) and a stub response state carrying g_true → `gate.passed`, |coupling − 1| < 0.2, residual power at the line lower than with c = 0 (seeds 0, 1, 2; 1200 s so the null is possible).
  - `test_unmodulated_line_gets_zero_coupling`: same without modulation → `coupling == 0j`.
  - `test_protected_window_bit_identical`: hard-edged burst in the protected window → templates `assert_array_equal` (with and without context).
  - `test_refine_without_response_raises` (in `tests/core/test_driver.py`): `refine(event, [CalibrationComponent()])` raises `ValueError` mentioning `response` and `gain_aware=False`; with `CalibrationComponent({"gain_aware": False})` it runs.
  - `test_save_load_round_trip_with_response`: synthetic event, `refine` with `[ResponseComponent(), CalibrationComponent()]`, save and load → `residual(ifo)` bit-equal.
- [ ] **Step 2: Run** the new tests — fail.
- [ ] **Step 3: Implement**; update `MODEL.md` (gain-aware template, gate, new lines and their origin from the line study, couplings near 35 Hz behave as 1/(1+G)).
- [ ] **Step 4: Run** `uv run pytest -q` — all pass.
- [ ] **Step 5: Commit** `feat(models): calibration v1.1 — gain-aware lines with a shared-cause gate; adds H1 37.3 and L1 33.7 Hz`.

### Task 5: `response_summary` and the GW150914 notebooks

**Files:**
- Modify: `src/overtone/diagnostics/{report.py, __init__.py}`, `tests/diagnostics/test_residual.py` (or a new `tests/diagnostics/test_report.py`)
- Modify: `Notebooks/smart_filters.ipynb`, re-execute `Notebooks/smart_filters_gallery.ipynb`; `README.md` (model list)

**Interfaces:**
- Consumes: `ResponseState` attributes; `CalibrationState`/`CalibrationLine`/`GateResult`.
- Produces: `response_summary(dec) -> pandas.DataFrame`, one row per ifo with columns `ifo, g_rms, g_merger, g_merger_err, inpaint_rms, n_lines, lines`; empty DataFrame with those columns if no `response` component is in the run. (A sibling of `report()` rather than a row inside it, so `report()`'s table keeps one schema.)

- [ ] **Step 1: Write failing tests:** `test_response_summary_columns` (synthetic run with response → one row per ifo, finite values); `test_response_summary_absent` (run without response → empty frame, same columns).
- [ ] **Step 2: Run** — fail. **Step 3: Implement**; export from `overtone.diagnostics`. **Step 4: Run** `uv run pytest -q` — pass.
- [ ] **Step 5: Notebook.** In `smart_filters.ipynb` run `[response, mains, calibration, signal]` (mains is v1.2 now). Add: a g(t) figure per detector (measured vs in-painted shaded, merger marked); the gate table (per calibration line: frequency, coupling, p-value, CV gain, passed); calibration and mains line excess before/after; `response_summary`. Update every number in the markdown from the executed outputs (including mains v1.2 and run time). Execute with `uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 Notebooks/smart_filters.ipynb`, then the gallery notebook the same way. Inspect every figure. Edit cells with nbformat; LaTeX in Python strings as raw strings.
- [ ] **Step 6: Commit** `docs(notebook): GW150914 run with response, gain-aware calibration and mains v1.2`.
