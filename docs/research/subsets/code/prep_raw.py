"""Binned moments of the raw-path whitened residual (overtone.rawpath, data/raw/<EVENT>-raw.npz), in the format of
docs/research/prepost/code/prep.py (so stat.py's DetEvent reads both): per detector, on a 1/8 s grid from the GPS,
n good samples, S2[b] = sum y_b^2, S4[b] = sum y_b^4 for the full band (b = 0) and 8 log bands 20-2000 Hz
(cos^2 roll-offs, applied to the whitened series), and the transient-mask flags.

A sample counts if the mask window is exactly 1, it lies >= 16 s inside the span and outside the protected window.
The whitened series is the float16 copy of the whole span, except within +-64 s where the float32 copy is used.

uv run python docs/research/subsets/code/prep_raw.py [--workers 4] [EVENT ...]  ->  <scratch>/batch2/bins_raw/"""
import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "prepost" / "code"))

import numpy as np
import scipy.fft as sfft

RAW = Path("/Users/thijs/Projects/overtone/data/raw")
SCR = Path(os.environ.get("BINS_RAW", "/private/tmp/claude-501/s/888114121113/scratchpad/batch2/bins_raw"))
DT, EDGE = 0.125, 16.0
BANDS = np.geomspace(20, 2000, 9)


def one(name):
    from overtone import rawpath
    from overtone.combine import gate_window
    from prep import band_window
    t_start = time.time()
    r = rawpath.load(RAW, name)
    p0, p1 = r["protect"]
    gps = r["gps"]
    lo = max(r[i]["t0"] for i in r["ifos"]) - gps + EDGE
    hi = min(r[i]["t0"] + r[i]["n"] / r[i]["fs"] for i in r["ifos"]) - gps - EDGE
    k0, k1 = int(np.ceil(lo / DT)), int(np.floor(hi / DT))
    nb = k1 - k0
    out = {"event": name, "gps": gps, "protect": np.array([p0, p1]), "k0": k0, "dt": DT, "bands": BANDS, "ifos": []}
    for ifo in r["ifos"]:
        d = r[ifo]
        fs, n = d["fs"], d["n"]
        x = d["white"].astype(np.float64)
        x[d["near_start"]:d["near_start"] + len(d["near"])] = d["near"]
        t = d["t0"] + np.arange(n) / fs - gps
        m = r["mask"][ifo]
        w = gate_window(t, [tuple(g) for g in m["gates"]], m["taper"])
        good = (w >= 1.0) & (t >= k0 * DT) & (t < k1 * DT) & ~((t >= p0) & (t < p1))
        kb = (np.floor(t / DT).astype(np.int64) - k0)[good]
        del w
        cnt = np.bincount(kb, minlength=nb)[:nb].astype(np.float64)
        S2, S4 = np.zeros((len(BANDS), nb)), np.zeros((len(BANDS), nb))
        xg = x[good]
        S2[0] = np.bincount(kb, xg * xg, nb)[:nb]
        S4[0] = np.bincount(kb, xg ** 4, nb)[:nb]
        X = sfft.rfft(x, workers=1)
        ff = sfft.rfftfreq(n, 1 / fs)
        del x, xg
        for b in range(len(BANDS) - 1):
            y = sfft.irfft(X * band_window(ff, BANDS[b], BANDS[b + 1]), n, workers=1)[good]
            y2 = y * y
            S2[b + 1] = np.bincount(kb, y2, nb)[:nb]
            S4[b + 1] = np.bincount(kb, y2 * y2, nb)[:nb]
            del y, y2
        flags = np.array([[g["start"], g["end"], g["peak_z"]] for g in m["flags"]]).reshape(-1, 3)
        out["ifos"].append(ifo)
        out[f"{ifo}_n"] = cnt.astype(np.float32)
        out[f"{ifo}_S2"], out[f"{ifo}_S4"] = S2, S4
        out[f"{ifo}_flags"], out[f"{ifo}_fs"] = flags, fs
        del X
    np.savez(SCR / f"{name}.npz", **out)
    return name, time.time() - t_start


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    SCR.mkdir(parents=True, exist_ok=True)
    names = a.events or sorted(p.name[:-8] for p in RAW.glob("*-raw.npz"))
    if not a.redo:
        names = [n for n in names if not (SCR / f"{n}.npz").exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        for name, dt in ex.map(one, names):
            print(f"{name}: {dt:.0f} s", flush=True)
