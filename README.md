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
Dev: `jupyterlab`, `ipykernel`, `nbconvert`.

## Layout
- `Notebooks/` — Jupyter notebooks
  - `01_example_gw_event.ipynb` — GW150914 strain + Q-transform/STFT spectrograms (env smoke test; needs network to fetch GWOSC data)
  - `02_processing_steps.ipynb` — GW150914 step by step: raw → 60 Hz notch → 30–500 Hz band-pass → matched-filter template → residual, each with strain + dynamic spectrum
  - `03_deterministic_components.ipynb` — find, test (envelope CV / phase / autocorrelation) and iteratively peel deterministic spectral lines; saves the fitted components to `data/`
  - `04_mains_wobble.ipynb` — 60 Hz grid-frequency wobble measured with magnetometer witnesses (GW170814 auxiliary release, 10 × 64 s per detector spread over 3 h): statistics, Matérn-3/2 model, harmonic locking, witness-template subtraction
  - `05_kalman_mains_tracker.ipynb` — witness-free Kalman tracker of the mains phase (EKF + RTS smoother, Matérn-3/2 wobble, 60/120/180 Hz jointly): validated against magnetometers on GW170814, then applied to the GW150914 hour (line removal, wobble re-fit, grid frequency at the merger); saves tracks to `data/`
- `src/overtone/` — shared code (`data.py`: strain loading/caching + range-request access to the GW170814 aux tar, `lines.py`: line finding, determinism test, sinusoid templates, peeling loop, `mains.py`: witness phase tracking, wobble statistics, phasor templates, `tracker.py`: Kalman mains-phase tracker and line template)
- `data/` — local strain files (gitignored); notebooks download what they need on first run
