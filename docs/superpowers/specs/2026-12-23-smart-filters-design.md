# Smart filters: a component framework for cleaning GW strain

Date: 2026-12-23 · Status: approved

## Intent

We want to remove every **known** noise source from gravitational-wave strain, so that we get a better view
of the signal. The signal must be preserved, because the research goal is to find **subtle new information**
in it, beyond what the standard waveform models capture.

Each noise source gets a **smart filter**: a physical model, researched in a notebook until it is good, and
then fitted to raw data and subtracted. We expect about 10 filter types: power mains, violin modes,
calibration lines, and others, and later short-lived noise such as glitches.

The data is split three ways:

1. **Known noise.** The smart filters. Each one is definitely not signal.
2. **Residual noise.** What is left once no pattern can be found any more.
3. **Signal.** It starts as a standard waveform and is open-ended.

Discovery happens between 2 and 3. Weak structure found in the residual can be labelled as signal by adding
a piece to the signal model.

## Goals

- One common shape for every component (noise filter or signal), so adding a new filter is routine:
  1. one module;
  2. one research notebook;
  3. one test file.
- **Joint estimation by iterative refinement (EM-like).** Each component fits the data minus all other
  components' current templates. The cycle repeats until it converges. Removing one source improves the
  estimate of another. With the signal as a component, this also separates overlapping noise (violin
  modes) from the signal.
- **Two levels of parameters:**
  - shared settings per component (e.g. mains wobble σ, ℓ), calibrated across many segments;
  - fitted values per segment (e.g. phase track, couplings).
- **Physical models, not generic filters.** Each noise component models what its source physically does,
  e.g. the wobbling grid phase for mains, instead of a notch. Generic sinusoid peeling (`lines.py`) is not
  a filter in this framework. It becomes a diagnostic that points at unexplained structure, which then
  needs its own researched model.
- **Model first, validate later.** Each component goes through stages:
  1. **research**: identify the source and look for a model;
  2. **fit**: the model fits well, i.e. the diagnostics show no pattern left in its footprint;
  3. **validated**: it passes the signal-preservation injection test, after tweaks if needed.

  Research and fitting are not slowed down by injection testing: a model that does not fit yet is not worth
  validating. Signal preservation is still a hard requirement. It is a gate on stage 3, before a component's
  output is trusted for signal analysis, not on stages 1 and 2.
- **A residual diagnostics suite.** It tells whether the residual is "pure noise", and it is the search tool
  for new signal structure.
- **Joint signal across detectors.** One signal model per event, fitted to H1 and L1 together. A feature
  must be coherent across detectors to count.

## Non-goals (for now)

- Glitch / transient components. The interface must allow them (time-localised, masked), but none is built
  in the first round.
- One big joint likelihood over all components (approach C). It stays possible for specific tightly
  coupled pairs, by fusing them into one component.
- Real-time or low-latency use, or a pipeline for many events at production scale.
- A full sky-localised, polarisation-resolved signal model (antenna patterns, sky position). The first
  version uses per-detector amplitude, phase and time offset within physical limits.

## Anti-goals (failure even if it "works")

- **A noise filter that absorbs signal.** Example: a violin model whose fit leans on merger-time data and
  eats ringdown content. Noise components must be cautious: better to leave a little noise than to take
  any signal.
- Filters coupled to each other through hidden order dependence or shared mutable state. Each must stay a
  self-contained module.
- A framework so abstract that a research notebook can no longer poke at a single component's internals.

## Constraints

- Python 3.12, uv, the existing `overtone` package (src layout), numpy/scipy/gwpy/pycbc.
- Research happens in notebooks. The framework must be easy to drive step by step from a notebook, and must
  expose each component's fitted state for inspection and plots.
- Data:
  - GWOSC 4 kHz strain, starting with GW150914 (H1 and L1, the 4096 s files in `data/`);
  - the GW170814 auxiliary release, for witness validation.
- Existing, validated building blocks to wrap and not rewrite:
  - `tracker.py`: Kalman mains tracker;
  - `lines.py`: line finder and determinism test, used by the diagnostics;
  - `mains.py`: witness tools.

## Approaches considered

- **A. Sum of components with iterative refinement (chosen).** Data = Σ components + residual.
  - A driver cycles through the components. Each refits to the partial residual (data minus all the others),
    with its own fitting method and masks, until nothing changes.
  - One pass is a plain pipeline, so it degrades gracefully.
  - Joint fitting emerges from the iterations (backfitting / EM).
  - Tightly coupled pairs can later be fused into one joint component.
- **B. Sequential pipeline** (fit, subtract, next). Simplest, but nothing is ever re-estimated: whatever an
  early filter wrongly absorbs is lost, and it cannot separate violin modes from signal. Rejected.
- **C. One joint model** (all parameters in one likelihood or state-space model). Most principled, but every
  new filter means rebuilding the joint model, and the fitting methods are mixed (least squares, Kalman,
  max likelihood). Does not scale to 10 types. Kept only as a local option inside A.

## Design (decided)

### Data: segments and events
- A **Segment** is one detector's strain over one contiguous span with no gaps: samples, sample rate, GPS
  start, detector name, event name, plus the masks that apply to it.
  - For GW150914 this is the 3840 s hour used in notebook 5 (GPS 1126256896 + 3840 s), H1 and L1.
  - *(Builder-check call.)* Shared settings are calibrated across segments, i.e. across events or files.
    Cutting one hour into several segments is allowed, but not required.
- An **Event** groups the segments of one event, one per detector. The signal component works on an Event;
  noise components work on Segments.
- **Masks are time intervals with a purpose.** The main one is the *protected* region: a window around the
  merger. Noise components must not use protected samples to fit. They still evaluate and subtract their
  template across the protected window, using their model to fill it in. Example: a violin mode's
  amplitude and phase are fitted outside the window and carried through it.

### Component (the common shape)
Every component, noise or signal, provides:
- an identity: name, version, and kind (`noise` or `signal`);
- **shared settings**, calibrated across many segments of one detector. The method depends on the component:
  max likelihood, least squares, or fixed from research. Example: mains wobble σ, ℓ; a slow-wander
  component.
- **fit**: given a partial residual for a segment (or an Event, for the signal), the masks and the shared
  settings, produce that segment's **fitted state**. The fitted state is inspectable, plottable and
  saveable.
- **template**: given a fitted state, produce the full-rate array this component contributes to the data.
- optionally **log-likelihood** of its fit, used for model comparison and for calibration.
- a declared **frequency/time footprint**: the bands and times it touches. It is used for:
  - diagnostics;
  - checking which components can interact;
  - keeping injection tests focused, once a component reaches the validation stage.

Shared settings and fitted state are kept separate, so the same calibrated model can be fitted to many
segments, and each fit keeps its own state.

### Driver: iterative refinement
- Input: an Event (its segments) and a list of components.
- First pass: components in a declared order. Noise components first, strongest first; the signal last.
- Later passes: every component refits to its partial residual. Repeat until the templates stop changing
  (relative change below a tolerance) or a pass limit is reached.
- It records per pass:
  - each component's change;
  - the residual diagnostics.

  This makes convergence (or oscillation between components) visible.
- The result holds:
  - the residual;
  - every component's fitted state and template;
  - the history.

  It can be saved to `data/` and reloaded.

### Signal component (joint across detectors)
- **Base piece:** a waveform from a template bank (IMRPhenomD via pycbc, as in notebook 2).
  - *(Decided.)* The masses (and other intrinsic parameters) come from one search at the start of a run and
    are **fixed during the run**. The refit rounds adjust only the per-detector amplitude, phase and time
    offset. A standard waveform with free masses could quietly absorb part of a real deviation, which would
    then not show up in the residual. Refitting the masses is an explicit choice between runs.
  - *(Builder-check call.)* The PSD used for whitening is estimated once per run, from the segment away from
    the merger, after the first pass. It is not re-estimated every round, so the driver does not chase a
    moving target.
  It is fitted jointly to both detectors of the Event: one waveform shape, and per detector an amplitude,
  phase and time offset. The relative offset is constrained to the light travel time (±10 ms between H1
  and L1).
  - Each detector is weighted by its own noise spectrum (whitened inner products).
- **Extra pieces:** the signal is a sum of pieces. Labelling residual structure as signal = adding a piece
  (e.g. a candidate overtone damped sinusoid, a deviation term), then rerunning the driver, so that noise
  components cannot take it back.
  - Every piece is joint across detectors, under the same coherence constraints.

### Residual diagnostics suite
Shared by everything. It reports, per segment and per band:
- whiteness (PSD against a smooth continuum);
- Gaussianity (kurtosis and tail counts of the whitened residual);
- remaining spectral lines (the line finder from `lines.py`) and their determinism;
- time-frequency excess (whitened Q-transform tile statistics, with the merger window reported separately);
- cross-detector coherence (residual cross-correlation within ±10 ms), the main tool for finding signal
  candidates.

It has two uses:
- the end point of each filter's research loop ("good enough" = no remaining pattern in its footprint);
- the search instrument for new signal structure.

### Signal-safety harness (later deliverable, the stage-3 gate)
- An **injection test**:
  1. take off-source data (away from the event);
  2. add a known waveform, including a ringdown with overtones;
  3. run the component, or the full driver;
  4. compare the recovered signal (signal component + residual) with what was injected.
- *(Decided.)* Injected data goes through **exactly the same pipeline** as real data: the same components,
  the full refit rounds, and the signal search at the start.
- *(Decided.)* There are two levels of "preserved":
  - **Global:** recovered matched-filter SNR within ~1% of the injection, and low mismatch. A noise component
    must pass this to reach stage 3 (validated).
  - **Ringdown:** the injection's ringdown includes explicit overtone modes (at least 220 + 221). Their
    fitted amplitudes from the cleaned data must match the injection within their statistical errors. This
    is the bar the full model must pass. It also sets how wide the protected merger window has to be.
- *(Builder-check call.)* Off-source data = the same hour, at times well away from the merger (≥ 100 s), at
  several injection times.

### Code layout (decided)
The repository is organised by **model**, not by numbered steps. Numbered notebooks suggested a sequence
that no longer exists, and they invite clashing numbers when several people contribute. Every model is one
self-contained folder, named after its source, so a contribution is one folder.

```
src/overtone/
  core/                 framework: Segment, Event, masks, Component base, refit driver,
                        registry, save/load
  models/               one folder per model, named after the source (no numbers)
    _template/          copy this to start a new model
    mains/
      MODEL.md          model card: physics, parameters, stage (research / fit / validated),
                        references
      model.py          the component (fit, template, shared settings)
      tracker.py        its own maths (moved from src/overtone/tracker.py; mains.py likewise)
      research/         notebooks named by topic, e.g. wobble_witness.ipynb
      tests/            fit check on simulated data
    calibration/        same layout
    signal/             same layout (joint H1+L1 waveform)
    violin/             later
  diagnostics/          residual suite; the line finder and determinism test from lines.py move here
  safety/               injection harness (later deliverable)
  data.py               GWOSC loading (unchanged)
Notebooks/
  01_example_gw_event.ipynb   kept as is (environment smoke test)
  smart_filters.ipynb         runs the framework on GW150914
docs/                         design documents, contributor guide (how to add a model)
```

- The registry discovers models by folder, so adding a model never means editing a central list.
- Each model's stage lives in its `MODEL.md`, so anyone can see what is validated.
- Notebooks 02–05 were scrapbook research. They are committed once so they stay in git history, and then
  removed. Their findings are carried by the model cards: notebooks 04–05 → `mains/MODEL.md`, the
  calibration-line frequencies from 03 → `calibration/MODEL.md`.
- Tests: pytest, added as a dev dependency. It collects each model's `tests/` folder plus the core tests.

### First deliverable
1. Core (Segment, Event, masks, component base, driver, saving).
2. Mains, calibration and signal components. *(Builder-check call.)* The shared settings use the research
   values (notebook 5's 2-component wobble fit), with the maximum-likelihood re-fit available as an option.
   The witness validation in notebook 5 counts as done for mains.
3. The diagnostics suite: the tool that tells when a model fits.
4. A notebook `06_smart_filters.ipynb` that runs the framework on GW150914 (H1 + L1):
   - convergence history;
   - before/after diagnostics;
   - the stage each component is at.

The safety harness and the injection tests come in a **later deliverable**, once the first-round models fit
well. Each component records its stage, so it is visible what has and has not been validated.

*(Builder-check call.)* Run time: a full driver run on GW150914 (2 detectors) should take minutes, not hours.

## Left to the builder
- Exact signatures, class names and data-container choices (dataclasses, etc.), in keeping with the
  existing code style.
- The save format (npz/pickle/HDF5) and file naming under `data/`.
- The convergence metric and tolerance, and the default pass limit.
- Handling of band-limiting and sample rates inside components (e.g. mains works on 50–190 Hz).
- The default width of the protected merger window. It should be configurable; it should cover the
  inspiral's last seconds through the ringdown.
- Which statistics and thresholds the diagnostics (and, later, the injection test) report, starting from the ones
  named above.
