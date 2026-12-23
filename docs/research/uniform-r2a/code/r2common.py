"""Shared helpers for round 2A (resonance prototype). Research code; reuses round 1's helpers."""
import sys
import numpy as np
HERE = __file__.rsplit("/", 1)[0]
sys.path.insert(0, HERE)
sys.path.insert(0, HERE.replace("uniform-r2a/code", "uniform/code"))
from common import (SCR as SCR1, FS, T0, GPS, TC, COL, cells, good_cols, smooth_psd, normalised, load)  # noqa
from overtone.dsp import fade_gaps

SCR = "/private/tmp/claude-501/s/888114121113/scratchpad/uniform-r2a/"
OUT = "/Users/thijs/Projects/overtone/docs/research/uniform-r2a/"
PROT = (TC - 4.0, TC + 1.0)          # protected window, s from segment start
N = 3840 * 4096
T = 3840.0


def fit_ok(n=N, fs=FS):
    t = np.arange(n) / fs
    ok = ~((t >= PROT[0]) & (t < PROT[1]))
    ok[0] = ok[-1] = False             # fade the segment ends too (the rfft is circular)
    return ok


def faded(x, fs=FS):
    y, w = fade_gaps(x, fit_ok(len(x), fs), fs, 0.5)
    return y


def spectrum(ifo, what="res"):
    """rfft of the faded residual (cached)."""
    p = SCR + f"cache/X_{ifo}_{what}.npy"
    try:
        return np.load(p)
    except FileNotFoundError:
        X = np.fft.rfft(faded(load(ifo, what)))
        np.save(p, X)
        return X


def S_at(ifo, f):
    z = np.load(SCR1 + "cache/psd_smooth.npz")
    return np.interp(f, z["f"], z[ifo])


def gain(ifo):
    z = np.load(SCR1 + "cache/run_v02.npz")
    return z[f"{ifo}_g_t"], z[f"{ifo}_g"]
