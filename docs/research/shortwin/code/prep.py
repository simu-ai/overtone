"""Features (lib.py) of every event at its merger and its 600 fake merger times -> <scratch>/shortwin/feat/<EVENT>.npz
(on-source float32, fakes float16, per detector; the channel normalisations for the injections).

uv run python docs/research/shortwin/code/prep.py [--workers 5] [EVENT ...]"""
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import scipy.fft as sfft  # noqa: E402

import lib  # noqa: E402

ROOT = HERE.parents[3]
RAW = ROOT / "data" / "raw"
SCR = Path(os.environ.get("SHORTWIN", "/private/tmp/claude-501/s/888114121113/scratchpad/shortwin"))
PRM = json.loads((HERE.parent / "params.json").read_text())


def load_series(name, ifo, r=None):
    """(lib.Series of x*w, psd_f, psd) for one detector of a raw-path event."""
    from overtone import rawpath
    from overtone.combine import gate_window
    r = r or rawpath.load(RAW, name)
    d = r[ifo]
    fs, n = d["fs"], d["n"]
    x = d["white"].astype(np.float64)
    x[d["near_start"]:d["near_start"] + len(d["near"])] = d["near"]
    t0 = d["t0"] - r["gps"]
    t = t0 + np.arange(n) / fs
    m = r["mask"][ifo]
    w = gate_window(t, [tuple(g) for g in m["gates"]], m["taper"])
    del t
    return lib.Series(x * w, w, t0, fs), None, None, r      # stored PSDs underflow float32 (see lib.whitened_ringdown)


def features(S, ev, psd_f, psd, refs, norms=None, protect=None, extra=None):
    """(tf, echo, norms) for reference times refs on series S. norms {(kind, b): value}: computed from S's clean
    off-source samples when None. extra: optional list of additional series (same length, linear in data) whose
    channel outputs are added with coefficients - see inject.py."""
    X = sfft.rfft(S.x, workers=1)
    own = norms is None
    if own:
        norms, nm = {}, lib.norm_mask(S, protect)
    parts = []
    for kind, b, fa, fb in ev.channels():
        a = lib.channel_outputs(X, S.n, S.fs, ev, psd_f, psd, kind, fa, fb)
        p = a.real ** 2 + a.imag ** 2
        del a
        if own:
            norms[(kind, b)] = float(np.mean(p[nm]))
        p /= norms[(kind, b)]
        if kind == "mf":
            parts.append((kind, b, lib.echo_from_power(S, ev, p, refs)))
        else:
            parts.append((kind, b, lib.tf_from_power(S, ev, p, refs, kind, b)))
        del p
    tf, echo = lib.assemble(ev, len(refs), parts)
    return tf, echo, norms


def one(name):
    t_start = time.time()
    prm = PRM[name]
    ev = lib.Event(name, prm)
    fakes = np.array(prm["fakes"])
    out, r = {}, None
    for ifo in ("H1", "L1"):
        S, psd_f, psd, r = load_series(name, ifo, r)
        refs = np.concatenate([[0.0], fakes]) + prm["peak"][ifo]
        tf, echo, norms = features(S, ev, psd_f, psd, refs, protect=prm["protect"])
        out[f"{ifo}_tf_on"], out[f"{ifo}_tf_fake"] = tf[0].astype(np.float32), tf[1:].astype(np.float16)
        out[f"{ifo}_echo_on"], out[f"{ifo}_echo_fake"] = echo[0].astype(np.float32), echo[1:].astype(np.float16)
        out[f"{ifo}_norm_keys"] = np.array([f"{k}:{b}" for k, b in norms])
        out[f"{ifo}_norm_vals"] = np.array(list(norms.values()))
        del S
    np.savez(SCR / "feat" / f"{name}.npz", **out)
    return name, time.time() - t_start


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="*")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    (SCR / "feat").mkdir(parents=True, exist_ok=True)
    names = a.events or sorted(PRM)
    if not a.redo:
        names = [n for n in names if not (SCR / "feat" / f"{n}.npz").exists()]
    if a.workers == 1:
        for n in names:
            print(*one(n), flush=True)
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            for name, dt in ex.map(one, names):
                print(f"{name}: {dt:.0f} s", flush=True)
