# Smart Filters (first deliverable) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganise `overtone` into a component framework ("smart filters"). Each noise source and the
signal is a self-contained model folder. An iterative refit driver splits GW strain into
known noise + signal + residual. Run it on GW150914.

**Architecture:**
- `core/`: Segment/Event data containers, the `Component` base class, a registry that discovers model
  folders, and a backfitting driver.
- Backfitting: each component refits to the data minus all other components' templates, until the
  templates stop changing.
- `models/<name>/`: one folder per model (code, `MODEL.md` card, research notebooks, tests). They wrap the
  existing validated maths (Kalman mains tracker, sinusoid fits, pycbc matched filter).
- `diagnostics/`: tells whether the residual is pattern-free.

**Tech Stack:** Python 3.12, uv, numpy, scipy, pandas, gwpy, pycbc (IMRPhenomD), pytest (new dev dependency).

**Spec:** `docs/superpowers/specs/2026-12-23-smart-filters-design.md` (approved). Read it before starting.

## Global Constraints

- Python `>=3.12,<3.14`. Run everything through `uv run`. New dependency: `pytest`, dev group only.
- Work on branch `smart-filters`. Commit after every task. Never push. Commit messages end with:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01VjRgNqFXJq8VDwtTBFf38t
  ```
- Model folders are named after the noise source, lower-case, **never numbered**. Notebooks are named by
  topic, never numbered (only `Notebooks/01_example_gw_event.ipynb` keeps its name).
- Noise components must never use protected samples (the merger window) to fit. They still evaluate their
  template across it.
- Signal masses are found once per run (first pass) and **fixed** for the rest of that run.
- The PSD for the signal fit is estimated **once per run**, from data away from the protected window.
- GW150914:
  - Segment = GPS `1126256896` + `3840` s, H1 and L1, 4096 Hz.
  - Merger GPS `1126259462.4`.
  - Default protected window: merger `−4 s … +1 s`.
- Mains settings (from notebook 5, 2-component wobble fit):

  | Detector | σ | ℓ | slow wander |
  |---|---|---|---|
  | H1 | 5.59e-3 Hz | 20.04 s | (15.19e-3 Hz, 240.13 s) |
  | L1 | 11.29e-3 Hz | 31.98 s | (8.53e-3 Hz, 253.39 s) |

  Shared by both: band (50, 190) Hz, bandwidth 2.0 Hz, knot_spacing 64 s, harmonics (1, 2, 3).
- Calibration line frequencies (O1):
  - H1: 35.9, 36.7, 331.9, 1083.7 Hz.
  - L1: 34.7, 35.3, 331.3, 1083.1 Hz.
- Model stages: `research`, `fit`, `validated`.
  - Initial stages: mains `fit`, calibration `research`, signal `research`.
  - Nothing is `validated` in this deliverable; the injection harness comes later.
- The data directory `data/` stays gitignored. Tests must not need network or the real data files. Only
  the notebook uses real data.

## Review Focus

1. **NaN gaps in strain** (the L1 file starts with 189 s of NaN). `load_event` must raise `ValueError`
   naming the detector and the gap. NaN must never reach a component. Test in Task 2.
2. **Protected window at or beyond a segment edge.**
   - The interval is clipped to the segment.
   - A window that covers the whole segment raises `ValueError`.

   Test in Task 2.
3. **Driver that does not converge** (components trading the same structure). It stops at `max_passes`,
   sets `converged=False` and keeps the full history. No exception. Test in Task 4.
4. **A component returning a bad template** (wrong length, non-finite, complex). The driver raises
   `ValueError` naming the component and the detector. Test in Task 4.
5. **A broken contributed model folder** (import error or missing `COMPONENT`). Discovery still returns all
   the other models, and reports the broken one in `registry.errors()`. Test in Task 3.

---

## File Structure

```
pyproject.toml                         + pytest dev dep, [tool.pytest.ini_options]
src/overtone/
  data.py                              + load_event()
  core/__init__.py                     re-exports the public names below
  core/segment.py                      Interval, Segment, Event
  core/component.py                    Stage, Footprint, Component
  core/registry.py                     discover(), get(), available(), stage(), errors()
  core/driver.py                       PassRecord, Decomposition, refine()
  models/__init__.py                   (empty)
  models/_template/{__init__.py, model.py, MODEL.md, research/README.md, tests/test_model.py}
  models/mains/{__init__.py, model.py, tracker.py (git mv), witness.py (git mv of mains.py), MODEL.md,
                research/README.md, tests/test_tracker.py, tests/test_model.py}
  models/calibration/{__init__.py, model.py, MODEL.md, research/README.md, tests/test_model.py}
  models/signal/{__init__.py, model.py, MODEL.md, research/README.md, tests/test_model.py}
  diagnostics/__init__.py
  diagnostics/lines.py                 git mv of src/overtone/lines.py (unchanged API)
  diagnostics/residual.py              whiten, whiteness, gaussianity, tf_excess, coherence
  diagnostics/report.py                report(decomposition) -> DataFrame
tests/core/{test_segment.py, test_registry.py, test_driver.py}
tests/diagnostics/test_residual.py
Notebooks/smart_filters.ipynb
docs/CONTRIBUTING.md                   how to add a model
README.md                              new layout
```

Each model package's `__init__.py` does `from .model import COMPONENT` and exposes nothing else. The
`COMPONENT` it exports is the component **class**, not an instance.

---

### Task 1: Restructure the package and add pytest

**Files:**
- Modify: `pyproject.toml`
- Move: `src/overtone/tracker.py` → `src/overtone/models/mains/tracker.py`
- Move: `src/overtone/mains.py` → `src/overtone/models/mains/witness.py`
- Move: `src/overtone/lines.py` → `src/overtone/diagnostics/lines.py`
- Create: `src/overtone/core/__init__.py`, `src/overtone/models/__init__.py`, `src/overtone/models/mains/__init__.py` (empty for now), `src/overtone/diagnostics/__init__.py`
- Test: `src/overtone/models/mains/tests/test_tracker.py`

**Interfaces:**
- Produces:
  - `overtone.models.mains.tracker` (same API as the old `overtone.tracker`). Its `from .mains import F_NOM`
    becomes `from .witness import F_NOM`.
  - `overtone.models.mains.witness` (old `overtone.mains`).
  - `overtone.diagnostics.lines` (old `overtone.lines`).

- [ ] **Step 1:** Run `uv add --dev pytest`. Add the following to `pyproject.toml`:
  ```toml
  [tool.pytest.ini_options]
  testpaths = ["tests", "src/overtone/models"]
  addopts = "--import-mode=importlib"
  ```
  Also add `exclude = ["**/research/**"]` under `[tool.hatch.build.targets.wheel]`.
- [ ] **Step 2: Write the test** `test_tracker.py::test_recovers_synthetic_wobble`. It is the synthetic check
  already proven in this session:
  - fs = 512, T = 64 s;
  - Matérn wobble simulated with `state_space(13e-3, 21.0, 1/fs)`, seed 1;
  - lines amplitudes {1: 3.0, 2: 0.2, 3: 0.8} with phases {0.4, −1.0, 2.0} on unit white noise;
  - assert the rms phase error over `params["use"]` (mean removed) is `< 0.02` rad;
  - assert `abs(|coeffs[0,0]| − 3.0) < 0.05`;
  - assert `line_excess` at 60 Hz after removal, on samples `4*fs : -4*fs`, is `< 2.0`.
- [ ] **Step 3:** `git mv` the three files and fix the imports. Grep the package for `overtone.tracker`,
  `overtone.mains` and `overtone.lines`; no references may remain under `src/`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: 1 passed.
- [ ] **Step 5:** Commit: `refactor: model-folder layout, move tracker/witness/lines, add pytest`.

### Task 2: Segment, Event, masks, and `load_event`

**Files:**
- Create: `src/overtone/core/segment.py`
- Modify: `src/overtone/data.py` (add `load_event`), `src/overtone/core/__init__.py`
- Test: `tests/core/test_segment.py`

**Interfaces:**
- Produces:
  - `Interval(start: float, end: float, purpose: str = "protected")`: frozen dataclass, GPS seconds.
  - `Segment`: dataclass with:
    - fields `data: np.ndarray`, `fs: float`, `t0: float`, `ifo: str`, `event: str`,
      `masks: tuple[Interval, ...] = ()`;
    - properties `n`, `duration`, `times` (seconds from `t0`, float64 array);
    - methods `fit_mask() -> np.ndarray[bool]` (True = may be used for fitting, i.e. outside every
      `purpose == "protected"` interval) and `with_data(data) -> Segment` (same metadata, new samples).
    - `__post_init__` rejects:
      - non-finite data (`ValueError` naming the ifo);
      - a protected interval that covers the whole segment.

      Intervals are clipped to the segment span; an interval that falls entirely outside is dropped.
  - `Event`: dataclass with fields `name: str`, `gps: float`, `segments: dict[str, Segment]`, and method
    `with_data(data: dict[str, np.ndarray]) -> Event`.
  - `overtone.data.load_event(name: str = "GW150914", t0: float = 1126256896, duration: float = 3840, protect: tuple[float, float] = (-4.0, 1.0)) -> Event`.
    - Uses `load_strain` and `EVENTS[name]`.
    - The protected interval is `(gps + protect[0], gps + protect[1])`.
    - It raises `ValueError(f"{ifo}: {k} NaN samples in [{t0}, {t0+duration}]")` before building a
      Segment.

- [ ] **Step 1: Write the tests.**
  - `test_fit_mask_excludes_protected`: fs = 16, 10 s segment, protected (t0+2, t0+3) →
    `fit_mask().sum() == 160 − 16`.
  - `test_interval_clipped_at_edge`: protected (t0−5, t0+1) → the first 16 samples are False.
  - `test_interval_outside_dropped`: `len(seg.masks) == 0`.
  - `test_full_cover_raises`: `pytest.raises(ValueError)`.
  - `test_nan_rejected`: `pytest.raises(ValueError, match="H1")`.
  - `test_with_data_keeps_metadata`.
  - `test_load_event_nan_gap_raises`: monkeypatch `overtone.data.load_strain` to return a gwpy
    `TimeSeries` with NaN in the first second; `match="L1"`.
- [ ] **Step 2:** Run `uv run pytest tests/core/test_segment.py -q`. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement `segment.py` and `load_event`.
- [ ] **Step 4:** Run the tests. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(core): Segment, Event, protected masks, load_event`.

### Task 3: Component base, registry, and the `_template` model

**Files:**
- Create: `src/overtone/core/component.py`, `src/overtone/core/registry.py`
- Create: `src/overtone/models/_template/` (`__init__.py`, `model.py`, `MODEL.md`, `research/README.md`, `tests/test_model.py`)
- Test: `tests/core/test_registry.py`

**Interfaces:**
- Produces, in `component.py`:
  - `class Stage(str, Enum)`: `RESEARCH = "research"`, `FIT = "fit"`, `VALIDATED = "validated"`.
  - `@dataclass(frozen=True) class Footprint`: `bands: tuple[tuple[float, float], ...]`,
    `times: tuple[tuple[float, float], ...] | None = None` (None = whole segment).
  - `class Component(abc.ABC)`:
    - class attributes `name: ClassVar[str]`, `version: ClassVar[str]`,
      `kind: ClassVar[Literal["noise", "signal"]]`;
    - `__init__(self, settings: dict | None = None)`: `self.settings = {**self.default_settings(), **(settings or {})}`;
    - `@classmethod default_settings(cls) -> dict`;
    - `footprint(self, ifo: str) -> Footprint`;
    - `fit(self, segment: Segment, previous=None) -> Any` (abstract; previous = this component's state
      from the last pass, or None);
    - `template(self, state, segment: Segment) -> np.ndarray` (abstract; real float64, length
      `segment.n`);
    - `fit_event(self, event: Event, previous: dict | None = None) -> dict[str, Any]`: default calls
      `fit` per detector;
    - `calibrate(self, segments: list[Segment]) -> dict`: default returns `self.settings` unchanged;
    - `loglik(self, state) -> float | None`: default `getattr(state, "loglik", None)`.
- Produces, in `registry.py` (discovery = `pkgutil.iter_modules(overtone.models.__path__)`, skipping names
  that start with `_`; each package must expose `COMPONENT`, a `Component` subclass):
  - `discover(refresh: bool = False) -> dict[str, type[Component]]`, keyed by `COMPONENT.name`;
  - `available() -> list[str]`;
  - `get(name: str) -> type[Component]` (`KeyError` lists the available names);
  - `stage(name: str) -> Stage`: parsed from the `stage:` line in the YAML-style front matter of the model's
    `MODEL.md`;
  - `errors() -> dict[str, str]`: folder name → error message, for folders that failed to import or have
    no `COMPONENT`.
- `_template/model.py`:
  - `class TemplateComponent(Component)`: name `"template"`, kind `"noise"`. It fits a constant offset on
    fit-mask samples and returns its state as a float.
  - `COMPONENT = TemplateComponent`.
  - Discovery skips `_template` (leading underscore). Its test imports it directly.
- `MODEL.md` front matter keys: `name`, `stage`, `kind`, `version`. Body sections: Source (physics),
  Model, Parameters (shared settings / fitted state), Fitting method, Evidence (what the stage is based
  on), References.

- [ ] **Step 1: Write the tests.**
  - `test_discovers_real_models`: `available()` ⊇ `{"mains", "calibration", "signal"}`. Mark it
    `xfail(strict=False)` until Task 7, then remove the mark in Task 7.
  - `test_template_component_roundtrip`: the offset is recovered, `template` length equals `segment.n`.
  - `test_broken_model_reported`: monkeypatch `overtone.models.__path__` to add a tmp dir with a package
    `broken` whose `__init__` raises `ImportError` →
    - `"broken" in errors()`;
    - discovery still returns the others.
  - `test_stage_parsed`: `stage` on a tmp `MODEL.md` with `stage: fit` returns `Stage.FIT`.
- [ ] **Step 2:** Run. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement `component.py`, `registry.py` and `_template/`. `research/README.md` says
  research notebooks go here, named by topic, never numbered.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: pass (+1 xfail).
- [ ] **Step 5:** Commit: `feat(core): Component base, model registry, _template model`.

### Task 4: Iterative refit driver

**Files:**
- Create: `src/overtone/core/driver.py`
- Test: `tests/core/test_driver.py`

**Interfaces:**
- Consumes: `Component`, `Event`, `Segment` (Tasks 2–3).
- Produces:
  - `@dataclass PassRecord`: `index: int`, `changes: dict[str, dict[str, float]]`
    (component → ifo → relative change), `seconds: float`.
  - `@dataclass Decomposition`:
    - fields: `event: Event`, `components: list[Component]`,
      `states: dict[str, dict[str, Any]]` and `templates: dict[str, dict[str, np.ndarray]]` (both
      component name → ifo → value), `history: list[PassRecord]`, `converged: bool`;
    - methods:
      - `residual(ifo) -> np.ndarray` (data − Σ all templates);
      - `known_noise(ifo) -> np.ndarray` (Σ noise-kind templates);
      - `signal(ifo) -> np.ndarray` (Σ signal-kind templates);
      - `save(path)` (pickle, also stores `{name: version}` of each component);
      - `@classmethod load(path) -> Decomposition`. It emits `UserWarning` if a stored version differs
        from the installed class's `version`.
  - `refine(event: Event, components: list[Component], max_passes: int = 5, tol: float = 1e-3, callback=None) -> Decomposition`.

Algorithm (backfitting):
```
templates[c][ifo] = 0 for all c
for p in range(max_passes):
    for c in components (list order):
        partial = {ifo: data[ifo] − Σ_{c' ≠ c} templates[c'][ifo]}
        states[c] = c.fit_event(event.with_data(partial), previous=states.get(c))
        new = {ifo: c.template(states[c][ifo], seg) for ifo, seg in event.segments.items()}
        validate each new array: 1-D float, length seg.n, all finite,
            else ValueError(f"{c.name}/{ifo}: ...")
        change[c][ifo] = ||new − old|| / max(||new||, 1e-300)   (pass 0: 1.0)
        templates[c] = new
    append PassRecord; callback(record) if given
    if p > 0 and all changes < tol: converged = True; break
```

- [ ] **Step 1: Write the tests** with two toy components defined in the test file. They are **not**
  orthogonal on a short span, so a single pass is visibly wrong:
  - `Trend`: least-squares line `a + b·t` on fit-mask samples;
  - `Tone`: least-squares sinusoid at a fixed 0.3 Hz.

  Data: fs = 10, 20 s, `1.0 + 0.2t + 2·sin(2π·0.3t + 0.5)` + N(0, 0.01²), seed 0.

  Tests:
  - `test_backfitting_converges_to_joint_fit`: `converged is True`; residual rms < 0.02; `Trend`'s
    slope within 1e-3 of 0.2.
  - `test_single_pass_is_worse`: with `max_passes=1`, the slope error is > 10× the converged one.
  - `test_nonconvergence_reported`: two identical `Tone` components (they trade the same structure
    forever, or converge slowly) with `max_passes=3, tol=1e-12` → `converged is False`,
    `len(history) == 3`, no exception.
  - `test_bad_template_raises`: a component returning `np.full(n, np.nan)` →
    `pytest.raises(ValueError, match="bad/H1")`.
  - `test_save_load_roundtrip(tmp_path)`: identical residual after load; bumping a class's `version`
    before load → `pytest.warns(UserWarning)`.
- [ ] **Step 2:** Run. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement `driver.py`. Export `refine` and `Decomposition` from `overtone.core`.
- [ ] **Step 4:** Run. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(core): backfitting refine() driver and Decomposition`.

### Task 5: `mains` model

**Files:**
- Create: `src/overtone/models/mains/model.py`, `MODEL.md`, `research/README.md`, `tests/test_model.py`
- Modify: `src/overtone/models/mains/__init__.py`, `src/overtone/models/mains/tracker.py`

**Interfaces:**
- Consumes: `track_mains`, `refit_coupling`, `MainsTrack` (tracker); `bandlimit` (witness).
- Change to `track_mains`: a new keyword `exclude: np.ndarray | None = None`, a boolean full-rate mask with
  True = do not use. A decimated sample is dropped from `use` if any full-rate sample in its
  `1/bandwidth` window is excluded. Default behaviour is unchanged.
- Produces: `MainsComponent(Component)`: name `"mains"`, version `"1.0"`, kind `"noise"`.
  - `default_settings()`: the per-ifo `sigma`, `ell`, `slow` from Global Constraints, plus `band`,
    `bandwidth`, `knot_spacing`, `harmonics`.
  - `fit(segment, previous)`: `track_mains(bandlimit(segment.data, fs, *band), fs, ..., exclude=~segment.fit_mask())`
    → `MainsTrack`.
  - `template(state, segment) = state.template(segment.times)`.
  - `footprint(ifo)`: bands `n·60 ± 1` for each harmonic.
  - `calibrate(segments)`: Nelder–Mead on summed `track_mains(...).loglik` over `log(sigma, ell, slow...)`
    with `iterations=2`, started from the current settings, as in notebook 5. Returns new settings for that
    segment's ifo. All segments must share one ifo; otherwise `ValueError`.
  - `COMPONENT = MainsComponent`.
- `MODEL.md`:
  - `stage: fit`.
  - Evidence:
    - witness-free phase vs magnetometer: 0.0065 rad (H1) / 0.027 rad (L1);
    - lines removed to 0.8–1.6× the noise floor on GW170814;
    - GW150914: H1 60 Hz 2983→1.07, L1 180 Hz 1032→1.0;
    - known gap: L1 60 Hz ≈ 3.4, from ±0.2 Hz amplitude-modulation sidebands.
  - References: research history in commit `54e547a` (`Notebooks/04_mains_wobble.ipynb`,
    `05_kalman_mains_tracker.ipynb`).

- [ ] **Step 1: Write the tests.**
  - `test_fit_template_removes_lines`: synthetic 64 s, fs = 512 Segment (as in Task 1); after
    `template`, line_excess at 60 Hz < 2.
  - `test_exclude_respected`: protected window over t ∈ [30, 34] s, and inside that window only, add a
    large 60.5 Hz burst. The fitted couplings must match those of the fit without the burst within 2%.
  - `test_footprint`: bands contain (59, 61), (119, 121) and (179, 181).
  - `test_registry_finds_mains`: `get("mains") is MainsComponent`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement the `exclude` keyword, `model.py` and `MODEL.md`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass, including Task 1's tracker test.
- [ ] **Step 5:** Commit: `feat(models): mains component wrapping the Kalman tracker`.

### Task 6: `calibration` model

**Files:**
- Create: `src/overtone/models/calibration/` (`__init__.py`, `model.py`, `MODEL.md`, `research/README.md`, `tests/test_model.py`)

**Interfaces:**
- Produces:
  - `@dataclass CalibrationState`: `lines: list[tuple[float, complex]]` (frequency in Hz, complex
    amplitude).
  - `CalibrationComponent(Component)`: name `"calibration"`, version `"1.0"`, kind `"noise"`.
    - Settings:
      - `frequencies` (per ifo, from Global Constraints);
      - `search_halfwidth = 0.02` Hz;
      - `band_halfwidth = 1.0` Hz.
    - `fit`: for each nominal f₀:
      1. band-limit the data to f₀ ± `band_halfwidth` with `witness.bandlimit`;
      2. refine the frequency as the maximiser of |Σ_k x_k e^{−2πif t_k}| over fit-mask samples. Use a
         401-point grid over ±`search_halfwidth`, then a parabolic refinement of the peak;
      3. fit the complex amplitude by least squares on the fit-mask samples.
    - `template = Σ Re(A·e^{2πif t})`.
    - `footprint`: f₀ ± `band_halfwidth`.
  - `COMPONENT = CalibrationComponent`.
- `MODEL.md`:
  - `stage: research`.
  - Physics: deliberately driven, oscillator-locked actuation lines (photon calibrator and
    electrostatic-drive lines), so a fixed frequency and steady amplitude is the physical model.
  - Open question for research: is the amplitude really steady over an hour? Check the envelope.

- [ ] **Step 1: Write the tests.**
  - `test_recovers_frequency_and_amplitude`: fs = 4096, 64 s, unit white noise plus 0.05·cos at
    36.7013 Hz, phase 1.1. Assert:
    - frequency within 2e-4 Hz;
    - |A| within 5%;
    - phase within 0.1 rad.
  - `test_protected_burst_ignored`: same as the mains exclude test, with the burst at 36.7 Hz.
  - `test_registry_finds_calibration`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(models): calibration-line component`.

### Task 7: `signal` model (joint H1+L1)

**Files:**
- Create: `src/overtone/models/signal/` (`__init__.py`, `model.py`, `MODEL.md`, `research/README.md`, `tests/test_model.py`)
- Modify: `tests/core/test_registry.py` (remove the xfail mark)

**Interfaces:**
- Produces:
  - `@dataclass SignalState`:
    - `m1: float`, `m2: float`;
    - `snr: complex` (complex matched-filter peak);
    - `t_peak: float` (seconds from segment `t0`);
    - `waveform: np.ndarray` and `w_start: float`: the aligned, scaled time-domain waveform and its start
      time, seconds from `t0`;
    - `psd`: a pycbc `FrequencySeries`, estimated once per run.
  - `SignalComponent(Component)`: name `"signal"`, version `"1.0"`, kind `"signal"`.
    - Settings:
      - `approximant="IMRPhenomD"`, `f_lower=20.0`;
      - `window=(-32.0, 32.0)` (fit window around `event.gps`);
      - `psd_span=512.0` (seconds of data ending 16 s before the protected window, for the one-off PSD);
      - `mass_grid=((30, 46, 1.0), (24, 42, 1.0))`;
      - `max_delay=0.010`.
    - `fit_event(event, previous)`:
      - **PSD:** taken from `previous` if given; otherwise estimated once (as notebook 2's `prepare`:
        highpass 15 Hz, `psd(4)`, interpolate, `inverse_spectrum_truncation`).
      - **Masses:** taken from `previous` if given (fixed for the run); otherwise a network-SNR grid
        search with m2 ≤ m1, as in notebook 2's `match()`.
      - **Peaks:** choose the H1 and L1 peaks jointly: maximise |z_H(t)|² + |z_L(t')|² subject to
        |t − t'| ≤ `max_delay`.
      - **Waveform:** build each detector's aligned, scaled waveform as notebook 2 does (unit-σ template ×
        complex SNR).
      - Returns `{ifo: SignalState}`.
    - `fit(segment, previous)` raises `NotImplementedError("signal is fitted per event")`.
    - `template`: zeros of length `segment.n`, with `waveform` added at `w_start`.
    - `footprint`: band (20, fs/2), times = the fit window.
  - `COMPONENT = SignalComponent`.
- `MODEL.md`:
  - `stage: research`.
  - Notes:
    - masses fixed per run (why: a free waveform could absorb a real deviation);
    - joint detectors and the ±10 ms constraint;
    - extra signal pieces (overtones) are future work.

- [ ] **Step 1: Write the tests.** Mark them `@pytest.mark.slow` and register the marker in `pyproject`.
  Synthetic Event:
  - H1 and L1, 64 s at 2048 Hz, white Gaussian noise with σ = 1e-21;
  - an IMRPhenomD 36+36 waveform scaled so the optimal SNR is ≈ 20 (H1) and ≈ 15 (L1, delayed 7 ms, sign
    flipped);
  - `mass_grid=((32, 40, 2.0), (32, 40, 2.0))` to keep it fast.

  Tests:
  - `test_recovers_injection`: masses (36, 36); |snr| within 10% of the injected SNR; |t_H − t_L − (−0.007)| < 1 ms.
  - `test_masses_fixed_with_previous`: calling `fit_event` with `previous` built at masses (34, 34) keeps
    (34, 34).
  - `test_template_length_and_finite`.
- [ ] **Step 2:** Run `uv run pytest src/overtone/models/signal -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Remove the xfail in `test_registry.py`.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(models): joint H1+L1 signal component, masses fixed per run`.

### Task 8: Residual diagnostics

**Files:**
- Create: `src/overtone/diagnostics/residual.py`, `src/overtone/diagnostics/report.py`
- Test: `tests/diagnostics/test_residual.py`

**Interfaces:**
- Produces, in `residual.py` (all of them take `mask` = samples to use, default all):
  - `whiten(x, fs, mask=None, fftlength=4.0) -> np.ndarray`: ASD from a median Welch over masked data,
    FFT-domain whitening; unit variance for Gaussian noise.
  - `whiteness(x, fs, band=(20, 2000), fftlength=16.0) -> dict`. Keys:
    - `max_ratio`: PSD over the running-median continuum (`diagnostics.lines.line_spectrum`);
    - `n_excess`: bins with ratio > 20.
  - `gaussianity(x, fs, mask=None) -> dict`. Keys, computed on whitened samples:
    - `excess_kurtosis`;
    - `tail_5sigma`: observed count of |z| > 5;
    - `expected_tail`: the Gaussian expectation, n·5.7e-7.
  - `tf_excess(x, fs, mask=None, seg=0.5, threshold=25.0) -> dict`. On the whitened STFT, tile energy over
    the per-frequency median. Keys: `n_tiles_over`, `max`.
  - `coherence(x_h, x_l, fs, t_center, half_window=0.5, max_lag=0.010, band=(30, 500), n_background=200) -> dict`.
    - The statistic is the maximum normalised cross-correlation of the whitened, band-passed residuals
      within ±`max_lag`, over a window at `t_center`.
    - The background is the same statistic at `n_background` random windows (seeded) away from
      `t_center`.
    - Keys: `stat`, `p_value`.
- Produces, in `report.py`:
  - `report(dec: Decomposition, stages=("raw", "known noise removed", "residual")) -> pd.DataFrame`. One
    row per (ifo, stage):
    - whiteness, gaussianity and tf_excess on fit-mask samples;
    - plus a separate row for the protected window's `tf_excess`.
  - `footprint_check(dec) -> pd.DataFrame`: for each noise component and ifo, the remaining
    `find_lines` peaks inside its footprint bands, as `line_excess` before and after.

- [ ] **Step 1: Write the tests.**
  - `test_white_noise_is_clean`: N(0, 1), fs = 1024, 128 s →
    - |excess_kurtosis| < 0.1;
    - `tail_5sigma` ≤ 3;
    - `n_tiles_over` ≤ 2;
    - `n_excess == 0`.
  - `test_line_detected`: plus 0.1·sin at 100 Hz → `n_excess ≥ 1`.
  - `test_burst_detected`: plus a sine-Gaussian of SNR ~20 at t = 60 s → `n_tiles_over ≥ 1`.
  - `test_coherence_finds_shared_burst`: the same burst in two noise streams, delayed 5 ms →
    `p_value < 0.01`. Independent noise only → `p_value > 0.05`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(diagnostics): residual suite and decomposition report`.

### Task 9: GW150914 notebook, README, contributor guide

**Files:**
- Create: `Notebooks/smart_filters.ipynb`, `docs/CONTRIBUTING.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: `load_event`, `registry.get/available/stage`, `refine`, `Decomposition`, `report`,
  `footprint_check`.

- [ ] **Step 1: Build the notebook** (keep the generator script out of the repo). Sections:
  1. A model table: name, kind, stage, version, from the registry.
  2. `event = load_event()`; components `[mains, calibration, signal]` in that order;
     `dec = refine(event, comps, max_passes=4)`.
  3. Convergence history plot: relative change per component per pass, log scale.
  4. `report(dec)` and `footprint_check(dec)` tables.
  5. ASD before/after over 20–2000 Hz for H1 and L1.
  6. Signal: masses, SNRs, ΔT, and the whitened strain ±0.2 s around the merger with the signal template.
  7. `coherence` of the residuals at the merger.
  8. `dec.save(DATA_DIR / "runs" / "GW150914_smart_filters.pkl")`.
- [ ] **Step 2:** Execute: `uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 Notebooks/smart_filters.ipynb`.
  Expected: no errors, and the run takes minutes. Inspect every figure. The H1 60 Hz line must go from
  about 3000 to about 1 in `footprint_check`, consistent with notebook 5.
- [ ] **Step 3: Write `docs/CONTRIBUTING.md`:**
  1. copy `models/_template` to `models/<source_name>`;
  2. set `name` and `kind`, and fill in `MODEL.md`;
  3. research in `research/<topic>.ipynb`, never numbered;
  4. implement `fit` and `template` (and `calibrate` if there are shared settings);
  5. add a simulated-data fit test;
  6. the stage rules: research → fit (diagnostics clean in its footprint) → validated (injection test;
     later harness);
  7. run `uv run pytest`.
- [ ] **Step 4: Update `README.md`.** Layout section matching the spec, and remove references to notebooks
  02–05 (note that they live in commit `54e547a`).
- [ ] **Step 5:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 6:** Commit: `docs: GW150914 smart-filters notebook, contributor guide, README`.
