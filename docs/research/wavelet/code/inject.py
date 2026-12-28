"""Sensitivity injections (prereg.json): (a) extra ringdown at the merger, (b) short broadband burst, (c) sparse
impulses at fixed power, into the real residual at the on-source reference and at 20 sets of fake times. Only the
post windows change (the injections are causal from r - 20 ms; the reference and mirror stretches end >= 4 s
before), so each injection re-transforms a short stretch [r - 2, r + 6] on the same 256-sample grid (identical
coefficients away from its ends) and reuses the reference rms -> <scratch>/wavelet/inj/<EVENT>.npy:
(21 realisations, 3 types, 7 amplitudes, DP) float32 rows of the post-window part of stack.py's layout.
Each realisation is gated with the merger zone at its own (fake) merger time (prep.RefDet; fixed null 2026-12-28).

uv run python docs/research/wavelet/code/inject.py [--workers 4]"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import scipy.fft as sfft  # noqa: E402

import lib  # noqa: E402
import prep  # noqa: E402

SCR = prep.SCR
PRM = prep.PRM
NSET, SEED2 = 20, 777
AMPS = {"ringdown": [0.2, 0.3, 0.4, 0.6, 0.8, 1.2, 1.6],          # eps (x rho_rd per detector)
        "burst": [2, 3, 4, 6, 8, 12, 16],                          # whitened SNR per detector
        "impulses": [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]}      # energy fraction f in [r, r + 1 s)
TYPES = list(AMPS)
NA = 7
NPW = len(lib.POSTW)
DP = 2 * NPW * lib.NN + NPW * lib.NB * (3 + lib.NH) + 2 * NPW * lib.NB


def realisations():
    """(NSET + 1, nev) row indices into stk rows (0 = on-source, 1.. = fake k-1), names in sorted order."""
    names = sorted(PRM)
    rng = np.random.default_rng(SEED2)
    return names, np.concatenate([np.zeros((1, len(names)), int), rng.integers(1, 301, (NSET, len(names)))])


def ringdown(t, f220, tau):
    h = np.where(t >= 0, np.exp(-np.clip(t, 0, None) / tau) * np.cos(2 * np.pi * f220 * t), 0.0)
    return h / np.sqrt(np.sum(h * h))


def burst(t, rng):
    n = len(t)
    x = rng.standard_normal(n)
    X = sfft.rfft(x)
    f = sfft.rfftfreq(n, 1 / lib.FS)
    X[(f < 20) | (f > 1000)] = 0
    x = sfft.irfft(X, n) * np.exp(-0.5 * ((t - 0.02) / 0.005) ** 2)
    return x / np.sqrt(np.sum(x * x))


def impulses(t, x, f, rng):
    """Change of the data: scale by sqrt(1 - f) in [0, 1) (5 ms cos^2 edges) and add 8 deltas of total energy
    f * (samples in [0, 1))."""
    e = 0.005
    g = np.ones(len(t))
    inside = (t >= 0) & (t < 1)
    g[inside] = np.sqrt(1 - f)
    for a, b in ((0, e), (1 - e, 1)):
        m = (t >= a) & (t < b)
        s = np.sin(0.5 * np.pi * ((t[m] - a) / e if a == 0 else (1 - t[m]) / e)) ** 2
        g[m] = 1 + (np.sqrt(1 - f) - 1) * s
    d = (g - 1) * x
    idx = rng.choice(np.flatnonzero((t >= e) & (t < 1 - e)), 8, replace=False)
    d[idx] += rng.choice([-1, 1], 8) * np.sqrt(f * inside.sum() / 8)
    return d


def post_row(fH, fL):
    """The post-window part of the stack row from the two detectors' features."""
    V = np.stack([fH["vnode"][:NPW], fL["vnode"][:NPW]])
    B = np.stack([fH["band"][:NPW], fL["band"][:NPW]])
    fin = np.isfinite(V)
    with np.errstate(invalid="ignore", divide="ignore"):
        vd = np.where(B[..., 0] > 0, B[..., 1] / B[..., 0], np.nan)
    both = np.isfinite(vd).all(0)
    cs = np.where(both, np.nanmin(np.where(np.isfinite(vd), vd, np.inf), 0), 0)
    return np.concatenate([np.where(fin, V, 0).sum(0).ravel(), fin.sum(0).ravel(), B.sum(0).ravel(), cs.ravel(),
                           both.ravel()]).astype(np.float32)


def one(name):
    t_start = time.time()
    names, real = realisations()
    e = names.index(name)
    prm = PRM[name]
    fakes = np.concatenate([[0.0], prm["fakes"]])
    out = np.zeros((NSET + 1, len(TYPES), NA, DP), np.float32)
    base_check = []
    rds, r = {}, None
    for ifo in ("H1", "L1"):
        rds[ifo] = prep.RefDet(name, ifo, r)           # gating follows the (fake) merger time: fixed null
        r = rds[ifo].r
    for s in range(NSET + 1):
        ref_idx = real[s, e]
        feats = {ifo: {} for ifo in rds}
        for ifo, rd in rds.items():
            with rd.at(fakes[ref_idx]) as det:
                pk = prm["peak"][ifo]
                p0r = prm["protect"][0] - pk
                rr = fakes[ref_idx] + pk
                full = lib.features(det, rr, p0r)
                i0 = int(np.floor(((rr - 2.0) - det.t0) * lib.FS / 256)) * 256
                L = int(8.0 * lib.FS)
                x = det.x[i0:i0 + L]
                t = det.t0 + (i0 + np.arange(L)) / lib.FS - rr
                c0 = lib.wpt(x)
                f0 = lib.features(det, rr, p0r, coeffs=c0, i0=i0, sig=full["sig"])
                base_check.append(float(np.nanmax(np.abs(f0["vnode"][:NPW] - full["vnode"][:NPW]))))
                rng = np.random.default_rng([SEED2, e, s, 0 if ifo == "H1" else 1])
                hr = ringdown(t, prm["f220"], prm["tau220"])
                hb = burst(t, rng)
                for ti, typ in enumerate(TYPES):
                    for ai, amp in enumerate(AMPS[typ]):
                        if typ == "ringdown":
                            d = amp * prm["rho_rd"][ifo] * hr
                        elif typ == "burst":
                            d = amp * hb
                        else:
                            d = impulses(t, x, amp, rng)
                        cd = lib.wpt(d)
                        c = {j: c0[j] + cd[j] for j in lib.LEVELS}
                        feats[ifo][(ti, ai)] = lib.features(det, rr, p0r, coeffs=c, i0=i0, sig=full["sig"])
        for ti in range(len(TYPES)):
            for ai in range(NA):
                out[s, ti, ai] = post_row(feats["H1"][(ti, ai)], feats["L1"][(ti, ai)])
    (SCR / "inj").mkdir(exist_ok=True)
    np.save(SCR / "inj" / f"{name}.npy", out)
    return name, time.time() - t_start, max(base_check)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    names = a.events or sorted(PRM)
    names = [n for n in names if not (SCR / "inj" / f"{n}.npy").exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        for name, dt, chk in ex.map(one, names):
            print(f"{name}: {dt:.0f} s, short-stretch check {chk:.2e}", flush=True)
