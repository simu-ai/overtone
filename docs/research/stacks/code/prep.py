"""Per event and detector: time-frequency cells of the masked full-band whitened residual at the merger and at
N_FAKE random off-source fake merger times, for both stack grids (lib.py). Also keeps, around the merger, the
normalised analytic band signals (for injections) and the whitened template's cells (expected fit deficit).

uv run python docs/research/stacks/code/prep.py [--workers 4] [EVENT ...]
Output: <scratch>/stacks/maps/<EVENT>.npz"""
import argparse
import json
import os
import sys
import time
import zlib
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "combine" / "code"))

import numpy as np
import scipy.fft as sfft
from scipy.signal import hilbert

import lib
import runs

SCR = Path(os.environ.get("STACKS_SCR", "/private/tmp/claude-501/s/888114121113/scratchpad/stacks/maps"))
N_FAKE = 1500
LOCAL = (-3.0, 2.0)
OFF = 30.0          # off-source: |t - merger| > OFF s
EDGE = 16.0
# resonance-model artefact at 504.8 Hz around the merger (step 0); fixed in resonance v1.1 (line-gap): STACKS_KEEP_ALL=1
EXCLUDE = set() if os.environ.get("STACKS_KEEP_ALL") else {("GW190517_055101", "H1")}
PARAMS = json.loads((HERE.parent / "params.json").read_text())


def one(name):
    from overtone.pipeline import whiten_full
    from overtone.combine import gate_window
    t_start = time.time()
    r = runs.load(name)
    mask = json.loads((runs.RUNS / f"{name}-lvk_mask.json").read_text())
    par = PARAMS[name]
    gps = r.gps
    segs = r.event.segments
    lo = max(s.t0 for s in segs.values()) + EDGE + 3
    hi = min(s.t0 + s.n / s.fs for s in segs.values()) - EDGE - 3
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    cand = rng.uniform(lo, hi, 20 * N_FAKE)
    cand = cand[np.abs(cand - gps) > OFF + 3][:N_FAKE]
    out = {"event": name, "gps": gps, "fake": cand - gps, "ifos": []}
    for ifo, seg in segs.items():
        if (name, ifo) in EXCLUDE:
            continue
        fs, n = seg.fs, seg.n
        f, P = r.psd(ifo)
        xw = whiten_full(r.residual(ifo), fs, f, P)
        t = seg.t0 + np.arange(n) / fs - gps
        m = mask[ifo]
        w = gate_window(t, [tuple(g) for g in m["gates"]], m["taper"])
        x = xw * w
        del xw
        sw = whiten_full(r.signal(ifo), fs, f, P)          # whitened template (unit amplitude: the run's)
        # merger: peak of the strain template's envelope
        h = r.signal(ifo)
        nz = np.flatnonzero(h)
        env = np.abs(hilbert(h[nz[0]:nz[-1] + 1]))
        t_m = float(t[nz[0] + int(np.argmax(env))])        # s from gps
        nf = sfft.next_fast_len(n, real=True)
        X = sfft.rfft(x, nf, workers=1)
        S = sfft.rfft(sw, nf, workers=1)
        off = (np.abs(t - t_m) > OFF) & (w >= 1) & (t > t[0] + EDGE) & (t < t[-1] - EDGE)
        Cw = (np.r_[0, np.cumsum(w * w)], np.r_[0, np.cumsum((w < 0.5).astype(np.float64))])
        loc = slice(int((t_m + LOCAL[0] - t[0]) * fs), int((t_m + LOCAL[1] - t[0]) * fs))
        refs = np.r_[t_m, out["fake"] + t_m]                # row 0 = the merger
        d = {"t_m": t_m, "fs": fs, "t_local0": float(t[loc.start]), "w_local": w[loc].astype(np.float32),
             "x_local": x[loc].astype(np.float32), "s_local": sw[loc].astype(np.float32),
             "s_energy": float(np.sum(sw * sw)), "off_fraction": float(off.mean())}
        for g, (FE, TE, fscale, tscale) in {"1": (lib.F1, lib.T1, 1.0, 1.0),
                                             "2": (lib.F2, lib.T2, par["f220"], par["M_s"])}.items():
            fe = FE * fscale
            idx = lib.bin_index(refs - t[0], TE * tscale, fs, 0.0, n)
            cells = np.full((len(refs), len(TE) - 1, len(fe) - 1), np.nan, dtype=np.float32)
            tcell = np.full((len(TE) - 1, len(fe) - 1), np.nan)
            norms, aloc = np.full(len(fe) - 1, np.nan), []
            for b in range(len(fe) - 1):
                fa, fb = fe[b], fe[b + 1]
                if fa < lib.F_OK[0] or fb > lib.F_OK[1]:
                    aloc.append(np.zeros(loc.stop - loc.start, dtype=np.complex64))
                    continue
                a = lib.analytic(X, nf, fs, fa, fb)[:n]
                p = a.real ** 2 + a.imag ** 2
                norm = float(np.mean(p[off]))
                norms[b] = norm
                aloc.append((a[loc] / np.sqrt(norm)).astype(np.complex64))
                del a
                C = np.r_[0, np.cumsum(p / norm)]
                cells[:, :, b] = lib.cells_from_cumsum(C, Cw, idx)
                del p, C
                a_s = lib.analytic(S, nf, fs, fa, fb)[:n]
                ps = (a_s.real ** 2 + a_s.imag ** 2) / norm
                Cs = np.r_[0, np.cumsum(ps)]
                tcell[:, b] = ((Cs[idx[0, 1:]] - Cs[idx[0, :-1]]) / (idx[0, 1:] - idx[0, :-1])) / d["s_energy"]
                del a_s, ps, Cs
            d[f"cells{g}"] = cells
            d[f"tpl{g}"] = tcell
            d[f"norm{g}"] = norms
            d[f"alocal{g}"] = np.array(aloc)
            d[f"fedges{g}"] = fe
        out["ifos"].append(ifo)
        for k, v in d.items():
            out[f"{ifo}_{k}"] = v
        del X, S
    np.savez(SCR / f"{name}.npz", **out)
    return name, time.time() - t_start


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    SCR.mkdir(parents=True, exist_ok=True)
    names = a.events or runs.all_events()
    with ProcessPoolExecutor(a.workers) as ex:
        for name, dt in ex.map(one, names):
            print(f"{name}: {dt:.0f} s", flush=True)
