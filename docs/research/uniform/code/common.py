"""Shared helpers for the uniform-residual round-1 diagnosis (research code, not part of src/)."""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt

SCR = "/private/tmp/claude-501/s/888114121113/scratchpad/uniform/"
FS = 4096.0
T0 = 1126256896.0
GPS = 1126259462.4
TC = GPS - T0                      # merger, s from segment start
BANDS = [(15, 60), (60, 300), (300, 1000), (1000, 2000)]
COL = {"H1": "#d6604d", "L1": "#4393c3"}
CAL = {"H1": (35.9, 36.7, 37.3, 331.9, 1083.7), "L1": (35.3, 34.7, 33.7, 331.3, 1083.1)}


def load(ifo, what="res"):
    z = np.load(SCR + "cache/run_v02.npz")
    return z[f"{ifo}_{what}"]


def cells(x, seconds, fs=FS):
    """Non-overlapping Hann STFT power, one-sided PSD units. Returns f, t_center, P[t, f]."""
    n = int(seconds * fs)
    m = len(x) // n
    w = np.hanning(n)
    norm = 2.0 / (fs * np.sum(w ** 2))
    P = np.empty((m, n // 2 + 1))
    for i in range(m):                         # loop keeps memory modest
        P[i] = np.abs(np.fft.rfft(x[i * n:(i + 1) * n] * w)) ** 2 * norm
    f = np.fft.rfftfreq(n, 1 / fs)
    t = (np.arange(m) + 0.5) * seconds
    return f, t, P


def good_cols(t, seconds, guard=30.0, edge=8.0, dur=3840.0):
    """Columns that avoid the merger +-guard s and the segment edges."""
    lo, hi = t - seconds / 2, t + seconds / 2
    return (hi < TC - guard) | (lo > TC + guard)


def smooth_psd(P, f, good, smooth_hz=4.0):
    """Robust, smooth, time-independent PSD: per-bin time median / ln2, then running median over frequency."""
    med = np.median(P[good], axis=0) / np.log(2.0)
    df = f[1] - f[0]
    k = int(round(smooth_hz / df)) | 1
    return median_filter(med, size=k, mode="nearest")


def normalised(x, seconds, smooth_hz=4.0):
    f, t, P = cells(x, seconds)
    good = good_cols(t, seconds)
    S = smooth_psd(P, f, good, smooth_hz)
    S[S <= 0] = np.inf
    return f, t[good], P[good] / S


def standard_clean(x, ifo, fs=FS):
    """The usual tutorial cleaning: 15-1900 Hz Butterworth band-pass + Q=30 notches at mains and cal lines."""
    sos = butter(8, [15, 1900], btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, x)
    for f0 in (60, 120, 180) + CAL[ifo]:
        b, a = iirnotch(f0, 30, fs)
        y = filtfilt(b, a, y)
    return y


def coloured_noise(S_onesided, n, fs=FS, seed=0):
    """Gaussian noise with one-sided PSD S given on rfftfreq(n) bins."""
    rng = np.random.default_rng(seed)
    X = (rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)) * np.sqrt(S_onesided * fs * n / 4)
    X[0] = 0
    return np.fft.irfft(X, n)
