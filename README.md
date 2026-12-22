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

Core packages: `gwpy`, `gwosc`, `numpy`, `scipy`, `matplotlib`, `astropy`, `h5py`, `pandas`.
Dev: `jupyterlab`, `ipykernel`, `nbconvert`.

## Layout
- `Notebooks/` — Jupyter notebooks
  - `01_example_gw_event.ipynb` — GW150914 strain + Q-transform/STFT spectrograms (env smoke test; needs network to fetch GWOSC data)
