# overtone
Gravitational Wave Review — research experiments and analysis on gravitational-wave data.

## Setup
Dependencies are managed with [uv](https://docs.astral.sh/uv/) (Python 3.12, pinned in `.python-version`).

```bash
uv sync                      # create .venv and install everything from uv.lock
uv run jupyter lab           # start JupyterLab
uv run python script.py      # run a script in the env
uv add <package>             # add a dependency
```

Core packages: `gwpy`, `gwosc`, `pycbc` (+ LALSuite waveforms), `numpy`, `scipy`, `matplotlib`, `astropy`, `h5py`, `pandas`.
Dev: `jupyterlab`, `ipykernel`, `nbconvert`, `pytest`.

## Usage
```bash
uv run pytest                # core, diagnostics and every model's tests (no network or data files needed)
uv run jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=2400 Notebooks/smart_filters.ipynb   # run the framework on GW150914
```

The smart-filters framework splits the strain into known noise (one physical model per noise source),
signal, and residual. The models are fitted jointly by iterative refinement (backfitting): each one refits to
the data minus all the others' templates until nothing changes. See
`docs/superpowers/specs/2026-12-23-smart-filters-design.md` for the design, and `docs/CONTRIBUTING.md` for
how to add a model.

## Layout
```
src/overtone/
  core/                 framework: Segment, Event, protected masks, Component base, refit driver
                        (refine, Decomposition), model registry, save/load
  models/               one folder per model, named after the source (never numbered)
    _template/          copy this to start a new model
    response/           common detector-gain wobble g(t) from the violin lines (no template)
    mains/              60 Hz power mains and harmonics (Kalman phase tracker, carrier envelope)
    calibration/        calibration lines, modulated by g(t) where a shared-cause gate passes
    comb/               combs (periodic disturbances): exact epoch fold per candidate comb, presence-tested
    resonance/          narrow stochastic lines and violin modes: Lorentzian/carrier Kalman per band,
                        square-root-Wiener template, optional per-run violin census
    signal/             joint H1+L1 compact-binary waveform
                        each model: MODEL.md (model card and stage), model.py, research/, tests/
  diagnostics/          residual suite: whiteness, Gaussianity, time-frequency excess, cross-detector
                        coherence, line finder; report(), footprint_check() and
                        response_summary() for a decomposition
  dsp.py                shared DSP helpers (baseband, bandlimit, fade_gaps, line_excess)
  data.py               GWOSC loading (load_strain, load_event) and the GW170814 auxiliary release
Notebooks/
  01_example_gw_event.ipynb   GW150914 strain and spectrograms (environment smoke test; needs network)
  smart_filters.ipynb         runs the framework on GW150914 (H1 + L1)
tests/                  core and diagnostics tests
docs/                   design documents, contributor guide (CONTRIBUTING.md)
data/                   local strain files and saved runs (gitignored); downloaded on first use
```

Each model's stage (`research` → `fit` → `validated`) is in its `MODEL.md`.

The earlier research notebooks 02–05 (processing steps, deterministic line peeling, mains wobble from
witnesses, Kalman mains tracker) were removed in the reorganisation; they live in commit `54e547a`. Their
findings are carried by the model cards (`models/mains/MODEL.md`, `models/calibration/MODEL.md`).
