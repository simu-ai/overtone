"""Wavelet-packet features (lib.py) of every event at its merger and its 300 fake merger times, plus the off-source
normalisation check -> <scratch>/wavelet/feat/<EVENT>.npz.

uv run python docs/research/wavelet/code/prep.py [--workers 4] [EVENT ...]"""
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

import lib  # noqa: E402

ROOT = HERE.parents[3]
RAW = ROOT / "data" / "raw"
SCR = Path(os.environ.get("WAVELET", "/private/tmp/claude-501/s/888114121113/scratchpad/wavelet"))
PRM = json.loads((HERE.parent / "params.json").read_text())
DESC_BINS = np.linspace(0, 12, 481)          # |u| histogram for the robust sigma


def load_det(name, ifo, r=None):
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
    return lib.Det(x * w, w, t0, fs), r


def describe(det, protect, chunk=128.0, trim=4.0):
    """Off-source per-node moments over the whole span's clean coefficients (>= 16 s inside, outside
    [p0 - 5, p1 + 5]), in chunks: n, sum c^2, sum c^4, and a |c| histogram (robust sigma; tail fractions
    |c| > 3, 4, 5 rms, interpolated on the 0.025-wide bins)."""
    L = int(chunk * lib.FS) // 256 * 256
    step = L - 2 * int(trim * lib.FS) // 256 * 256
    tr = (L - step) // 2
    S = np.zeros((lib.NN, 3))
    H = np.zeros((lib.NN, len(DESC_BINS) - 1))
    for i0 in range(0, det.n - L + 1, step):
        c = lib.wpt(det.x[i0:i0 + L])
        for j in lib.LEVELS:
            C = c[j]
            nj = C.shape[1]
            cen = i0 + np.arange(nj) * 2 ** j + lib.DELTA[j].mean()
            t = det.t0 + cen / lib.FS
            ok = ~det.bad_level(i0, j, nj) & (cen >= i0 + tr) & (cen < i0 + L - tr)
            ok &= (t >= det.t0 + 16) & (t <= det.t0 + det.n / lib.FS - 16)
            ok &= ~((t >= protect[0] - 5) & (t <= protect[1] + 5))
            Cg = C[:, ok]
            sl = lib.LEVEL_SL[j]
            S[sl, 0] += Cg.shape[1]
            S[sl, 1] += (Cg ** 2).sum(1)
            S[sl, 2] += (Cg ** 4).sum(1)
            for k in range(C.shape[0]):
                H[sl.start + k] += np.histogram(np.abs(Cg[k]), DESC_BINS)[0]
    rms = np.sqrt(S[:, 1] / S[:, 0])
    kurt = (S[:, 2] / S[:, 0]) / (S[:, 1] / S[:, 0]) ** 2 - 3
    cdf = np.cumsum(H, 1) / H.sum(1, keepdims=True)
    med = np.array([np.interp(0.5, cdf[k], DESC_BINS[1:]) for k in range(lib.NN)])
    sf = 1 - cdf                                    # survival at the bins' upper edges, interpolated at x rms
    tails = np.array([[np.interp(x * rms[k], DESC_BINS[1:], sf[k]) for x in (3, 4, 5)] for k in range(lib.NN)])
    return {"n": S[:, 0], "rms": rms, "rsig": med * 1.482602, "kurt": kurt, "tails": tails}


def one(name):
    t_start = time.time()
    prm = PRM[name]
    fakes = np.array(prm["fakes"])
    out, r = {}, None
    for ifo in ("H1", "L1"):
        det, r = load_det(name, ifo, r)
        pk = prm["peak"][ifo]
        p0r = prm["protect"][0] - pk
        refs = np.concatenate([[0.0], fakes]) + pk
        V = np.zeros((len(refs), lib.NW, lib.NN), np.float32)
        B = np.zeros((len(refs), lib.NW, lib.NB, 3 + lib.NH), np.float32)
        R = np.zeros((len(refs), lib.NB, 2 + lib.NH), np.float32)
        for i, rr in enumerate(refs):
            f = lib.features(det, rr, p0r)
            V[i], B[i], R[i] = f["vnode"], f["band"], f["ref"]
            if i == 0:
                out[f"{ifo}_sig_on"] = np.concatenate([f["sig"][j] for j in lib.LEVELS])
        for k, v in (("vnode", V), ("band", B), ("ref", R)):
            out[f"{ifo}_{k}"] = v
        d = describe(det, prm["protect"])
        for k, v in d.items():
            out[f"{ifo}_desc_{k}"] = v
        del det
    np.savez(SCR / "feat" / f"{name}.npz", **out)
    return name, time.time() - t_start


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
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
