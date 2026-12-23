"""Shared helpers for the band59 study (research code)."""
import numpy as np
SCR = "/private/tmp/claude-501/s/888114121113/scratchpad/band59/"
FS = 4096.0
TC = 1126259462.4 - 1126256896.0
COL = {"H1": "#d6604d", "L1": "#4393c3"}
_Z = None
def load(ifo, what="res"):
    global _Z
    if _Z is None: _Z = np.load(SCR + "cache.npz")
    if what == "raw":
        return sum(_Z[f"{ifo}_{k}"] for k in ("res", "response", "mains", "calibration", "comb", "signal"))
    return _Z[f"{ifo}_{what}"]

def baseband(x, f0, bw, fs=FS, dec=64):
    """Complex heterodyne at f0, FFT brick-wall low-pass |nu|<bw, decimate by dec. Returns t, z (z such that x ~ Re z e^{i2pi f0 t}*... )."""
    n = len(x); X = np.fft.fft(x); f = np.fft.fftfreq(n, 1 / fs)
    m = (f > f0 - bw) & (f < f0 + bw)
    Y = np.zeros(n, complex); Y[m] = X[m]
    y = np.fft.ifft(Y) * 2
    t = np.arange(n) / fs
    z = (y * np.exp(-2j * np.pi * f0 * t))[::dec]
    return t[::dec], z

def stft(x, seconds, fs=FS, step=None):
    n = int(seconds * fs); step = n if step is None else int(step * fs)
    w = np.hanning(n); norm = 2.0 / (fs * np.sum(w ** 2))
    starts = np.arange(0, len(x) - n + 1, step)
    P = np.empty((len(starts), n // 2 + 1))
    for i, s in enumerate(starts):
        P[i] = np.abs(np.fft.rfft(x[s:s + n] * w)) ** 2 * norm
    return np.fft.rfftfreq(n, 1 / fs), (starts + n / 2) / fs, P

def good(t, half, guard=30.0):
    return (t + half < TC - guard) | (t - half > TC + guard)
