"""Shared helpers for uniform-residual round 2B (mains fixes, time-varying PSD). Research code, not part of src/.

Inputs: the frozen run snapshot (round-1 cache run_v02.npz: raw strain and every component template) and the
segment metadata. The mains model sees, as in the backfitting driver, raw - (all other templates)."""
import pickle
import sys

import numpy as np

UNI = "/private/tmp/claude-501/s/888114121113/scratchpad/uniform/"
SCR = "/private/tmp/claude-501/s/888114121113/scratchpad/uniform-r2b/"
FS = 4096.0
TC = 1126259462.4 - 1126256896.0          # merger, s from segment start (2566.4)
PROT = (TC - 4.0, TC + 1.0)               # protected window, s from segment start
COL = {"H1": "#d6604d", "L1": "#4393c3"}
OTHERS = ("response", "calibration", "comb", "signal")

_Z = None


def npz():
    global _Z
    if _Z is None:
        _Z = np.load(UNI + "cache/run_v02.npz")
    return _Z


def get(ifo, what):
    return npz()[f"{ifo}_{what}"]


def partial(ifo):
    """What the mains component is fitted on in the driver: raw minus every other component's template."""
    x = get(ifo, "raw").astype(float).copy()
    for c in OTHERS:
        x -= get(ifo, c)
    return x


def segment(ifo, data):
    from overtone.core.segment import Segment
    m = pickle.load(open(SCR + "cache/segmeta.pkl", "rb"))[ifo]
    return Segment(data=data, fs=m["fs"], t0=m["t0"], ifo=ifo, event=m["event"], masks=m["masks"])


def states():
    return pickle.load(open(UNI + "cache/states.pkl", "rb"))


# ---------------------------------------------------------------- line baseband (as round 1, linebb.py)
def baseband1(x_or_X, f0, fsd=1.0, B=1.0):
    """Complex envelope of the flat band f0 +- B/2 at rate fsd; a sinusoid A cos(2 pi f0 t + th) -> A e^{i th}."""
    X = x_or_X if np.iscomplexobj(x_or_X) else np.fft.rfft(x_or_X)
    N = 2 * (len(X) - 1)
    df = FS / N
    M = int(round(N / FS * fsd))
    j0 = int(round(f0 / df))
    h = int(round(B / 2 / df))
    sub = np.zeros(M, complex)
    js = np.arange(j0 - h, j0 + h)
    sub[(js - j0) % M] = X[js]
    y = np.fft.ifft(sub) * M * 2 / N
    t = np.arange(M) / fsd
    y *= np.exp(2j * np.pi * (j0 * df - f0) * t)
    return t, y


def noise_norm(ifo, f0):
    z = np.load(UNI + "cache/psd_smooth.npz")
    return np.sqrt(2 * np.interp(f0, z["f"], z[ifo]))


def good1(t, edge=8.0, guard=30.0):
    return (np.abs(t - TC) > guard) & (t > edge) & (t < t[-1] - edge)


def line_blocks(res, ifo, f0, n=None, phase_fn=None, blk=16, half=0.5, S=None):
    """Line residue per block: Hann STFT of non-overlapping ``blk`` s blocks, excess power within f0 +- half Hz
    over the smooth noise PSD, in Hz-eq (sum (P/S - 1) df). Local in time (no wrap-around of a full FFT).
    Returns block centres, excess, mask of blocks clear of the merger (+-30 s)."""
    m = int(blk * FS)
    nb = len(res) // m
    w = np.hanning(m)
    f = np.fft.rfftfreq(m, 1 / FS)
    k = np.abs(f - f0) <= half
    if S is None:
        z = np.load(UNI + "cache/psd_smooth.npz")
        S = np.interp(f[k], z["f"], z[ifo])
    norm = 2.0 / (FS * np.sum(w ** 2))
    X = res[: nb * m].reshape(nb, m)
    ex = np.empty(nb)
    for i in range(nb):
        P = np.abs(np.fft.rfft(X[i] * w)[k]) ** 2 * norm
        ex[i] = np.sum(P / S - 1) * (f[1] - f[0])
    tb = (np.arange(nb) + 0.5) * blk
    return tb, ex, np.abs(tb - TC) > 30 + blk / 2
