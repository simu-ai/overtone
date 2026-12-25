"""Transient mask (overtone.combine.transient_mask) of every -lvk run: data/runs/<EVENT>-lvk_mask.json.

uv run python docs/research/combine/code/masks.py [--workers 4] [EVENT ...]"""
import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
sys.path.insert(0, __file__.rsplit("/", 1)[0])

import numpy as np

import runs


def window_from(mask_json, ifo, t):
    """The gate window of ``ifo`` on times ``t`` (s from the merger) from a saved mask."""
    from overtone.combine import gate_window
    m = mask_json[ifo]
    return gate_window(t, [tuple(g) for g in m["gates"]], m["taper"])


def one(name):
    from overtone import combine
    from overtone.pipeline import whiten_full
    t0 = time.time()
    r = runs.load(name)
    out = {"event": name, "gps": r.gps, "protect": list(r.protect)}
    for ifo, seg in r.event.segments.items():
        f, P = r.psd(ifo)
        x = whiten_full(r.residual(ifo), seg.fs, f, P)
        t = seg.t0 + seg.times - r.gps
        m = combine.transient_mask(x, seg.fs, t)
        near = (np.abs(t) <= 32)
        prot = (t >= r.protect[0]) & (t <= r.protect[1])
        w = m["window"]
        out[ifo] = {"gates": [list(g) for g in m["gates"]], "taper": m["taper"], "zone": list(m["zone"]),
                    "flags": m["flags"], "fraction_zeroed": m["fraction_zeroed"], "sigma": m["sigma"],
                    "thresholds": m["thresholds"], "settings": {k: v for k, v in m["settings"].items()},
                    "fraction_zeroed_32s": float(np.mean(1 - w[near])),
                    "fraction_zeroed_protected": float(np.mean(1 - w[prot])),
                    "n_flags": len(m["flags"]), "n_gates": len(m["gates"])}
        del x
    (runs.RUNS / f"{name}-lvk_mask.json").write_text(json.dumps(out, indent=1))
    return name, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    names = a.events or runs.all_events()
    with ProcessPoolExecutor(a.workers) as ex:
        for name, dt in ex.map(one, names):
            print(f"{name}: {dt:.0f} s", flush=True)
