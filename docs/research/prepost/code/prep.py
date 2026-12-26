"""Per event and detector: binned moments of the masked full-band whitened residual, full band and in log-spaced
bands, on a 1/8 s grid aligned to the event GPS. Everything else (pre/post windows at the merger and at fake
merger times, nulls, injections) is built from these sums in stat.py.

Order (envelope lesson): whiten the whole series with the run's own PSD (0 Hz to Nyquist, one FFT), then band-pass
the whitened series (frequency window with cos^2 roll-offs, real output), then cut. A sample counts only if the
transient-mask window is exactly 1 (no gate, no taper), it lies >= EDGE s inside the span and outside the
protected window. Per bin: n (good samples), S2[b] = sum y_b^2, S4[b] = sum y_b^4; b = 0 is the full band.

uv run python docs/research/prepost/code/prep.py [--workers 6] [EVENT ...]
Output: <scratch>/prepost/bins/<EVENT>.npz"""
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
sys.path.insert(0, str(HERE.parents[1] / "combine" / "code"))

import numpy as np
import scipy.fft as sfft

import runs

SCR = Path(os.environ.get("PREPOST_SCR", "/private/tmp/claude-501/s/888114121113/scratchpad/prepost/bins"))
DT = 0.125                                   # bin width (s)
EDGE = 16.0                                  # s dropped at each span end
BANDS = np.geomspace(20, 2000, 9)            # 8 log bands, 20-2000 Hz
INJ = tuple(float(v) for v in os.environ["PREPOST_INJ"].split(",")) if os.environ.get("PREPOST_INJ") else None


def band_window(f, fa, fb):
    r = max(2.0, 0.1 * (fb - fa))
    H = np.zeros(len(f))
    H[(f >= fa) & (f <= fb)] = 1
    lo = (f > fa - r) & (f < fa)
    H[lo] = np.sin(0.5 * np.pi * (f[lo] - fa + r) / r) ** 2
    hi = (f > fb) & (f < fb + r)
    H[hi] = np.cos(0.5 * np.pi * (f[hi] - fb) / r) ** 2
    return H


def one(name):
    from overtone.pipeline import whiten_full
    from overtone.combine import gate_window
    t_start = time.time()
    r = runs.load(name)
    mask = json.loads((runs.RUNS / f"{name}-lvk_mask.json").read_text())
    p0, p1 = r.protect
    segs = r.event.segments
    lo = max(s.t0 for s in segs.values()) - r.gps + EDGE
    hi = min(s.t0 + s.n / s.fs for s in segs.values()) - r.gps - EDGE
    k0, k1 = int(np.ceil(lo / DT)), int(np.floor(hi / DT))        # bins [k*DT, (k+1)*DT) from gps
    nb = k1 - k0
    out = {"event": name, "gps": r.gps, "protect": np.array([p0, p1]), "k0": k0, "dt": DT, "bands": BANDS,
           "ifos": []}
    for ifo, seg in segs.items():
        fs, n = seg.fs, seg.n
        f, P = r.psd(ifo)
        x = whiten_full(r.residual(ifo), fs, f, P)
        t = seg.t0 + np.arange(n) / fs - r.gps
        if INJ:                                  # check of stat.py's binned injection: white noise of x times the
            xi, Ti = INJ                         # unit whitened level over [p1, p1 + T] (time domain, whitened)
            k = (t >= p1) & (t < p1 + Ti)
            x[k] += np.sqrt(xi) * np.random.default_rng(1).standard_normal(int(k.sum()))
        m = mask[ifo]
        w = gate_window(t, [tuple(g) for g in m["gates"]], m["taper"])
        good = (w >= 1.0) & (t >= k0 * DT) & (t < k1 * DT) & ~((t >= p0) & (t < p1))
        kb = np.floor(t / DT).astype(np.int64) - k0
        kb = kb[good]
        del w
        cnt = np.bincount(kb, minlength=nb)[:nb].astype(np.float64)
        S2 = np.zeros((len(BANDS), nb))
        S4 = np.zeros((len(BANDS), nb))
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
        out[f"{ifo}_S2"] = S2.astype(np.float64)
        out[f"{ifo}_S4"] = S4.astype(np.float64)
        out[f"{ifo}_flags"] = flags
        out[f"{ifo}_fs"] = fs
        del X
    np.savez(SCR / f"{name}.npz", **out)
    return name, time.time() - t_start


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    SCR.mkdir(parents=True, exist_ok=True)
    names = a.events or runs.all_events()
    with ProcessPoolExecutor(a.workers) as ex:
        for name, dt in ex.map(one, names):
            print(f"{name}: {dt:.0f} s", flush=True)
