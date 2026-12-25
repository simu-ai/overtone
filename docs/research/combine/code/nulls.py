"""Injection-calibrated leftover null (overtone.combine.injection_null) of every -lvk run, with its transient mask
(data/runs/<EVENT>-lvk_mask.json, masks.py) applied to the residual on- and off-source:
data/runs/<EVENT>-lvk_null.npz.

uv run python docs/research/combine/code/nulls.py [--workers 5] [--n 100] [--candidates 400] [EVENT ...]"""
import argparse
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])

import numpy as np

import runs
from masks import window_from


def one(args):
    name, n, cand = args
    from overtone import combine
    t0 = time.time()
    path = runs.RUNS / f"{name}-lvk_null.npz"
    if path.exists():
        return name, 0.0, "exists"
    r = runs.load(name)
    mask = json.loads((runs.RUNS / f"{name}-lvk_mask.json").read_text())
    gates = {}
    for ifo, seg in r.event.segments.items():
        gates[ifo] = window_from(mask, ifo, seg.t0 + seg.times - r.gps)
    out = combine.injection_null(r, n=n, candidates=cand, gates=gates)
    arrays = {k: np.asarray(v) for k, v in out.items() if isinstance(v, (int, float, str, np.ndarray, np.floating))}
    arrays["seconds"] = time.time() - t0
    np.savez_compressed(path, **arrays)
    return name, time.time() - t0, f"p_naive {out['p_naive']:.3f} p_lin {out['p_lin']:.3f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="*")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--candidates", type=int, default=400)
    a = ap.parse_args()
    names = a.events or runs.all_events()
    with ProcessPoolExecutor(a.workers) as ex:
        for name, dt, msg in ex.map(one, [(nm, a.n, a.candidates) for nm in names]):
            print(f"{name}: {dt:.0f} s {msg}", flush=True)
