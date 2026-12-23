"""Census version of lines/common.py: same API, event chosen by the EVENT environment variable.
Caches (H1.npy, H1_k.npy, spectra.pkl, ...) live in census/ev/<EVENT>/ (the working directory)."""
import numpy as np, os, sys
from pathlib import Path
from scipy.ndimage import median_filter
sys.path.insert(0, "/private/tmp/claude-501/s/888114121113/scratchpad/census")
from evcfg import EV, evdir
EVENT = os.environ.get("EVENT", "GW150914")
_e = EV[EVENT]
ROOT = Path("/Users/thijs/Projects/overtone")
SCR = evdir(EVENT)
FS = 4096
T0 = _e["t0"]
DUR = _e["dur"]
GPS = _e["gps"]
COL = {"H1": "#d6604d", "L1": "#4393c3"}
EXCL = (-30.0, 30.0)
PROT = _e["protect"]

def load(ifo):
    cache = SCR / f"{ifo}.npy"
    if cache.exists():
        return np.load(cache)
    import h5py
    with h5py.File(_e["files"][ifo], "r") as h:
        x = h["strain/Strain"][()]
        start = h["meta/GPSstart"][()]
    i0 = int((T0 - start) * FS)
    x = x[i0:i0 + DUR * FS].astype(np.float64)
    assert np.isfinite(x).all(), f"{EVENT} {ifo}: NaN"
    np.save(cache, x)
    return x

def t_rel_merger():
    return GPS - T0

def good_mask(n=DUR*FS, excl=EXCL):
    t = np.arange(n) / FS
    m = np.ones(n, bool)
    tm = GPS - T0
    m[(t >= tm + excl[0]) & (t < tm + excl[1])] = False
    return m
def welch_excl(x, seglen, excl=EXCL, avg="median", overlap=0.5, return_segs=False):
    """Welch PSD (Hann) using only segments that do not touch the merger exclusion window."""
    n = int(seglen * FS); step = int(n * (1 - overlap))
    w = np.hanning(n); norm = FS * (w ** 2).sum()
    tm = (GPS - T0) * FS
    lo, hi = tm + excl[0] * FS, tm + excl[1] * FS
    P = []
    for s in range(0, len(x) - n + 1, step):
        if s + n > lo and s < hi:
            continue
        seg = x[s:s + n]
        X = np.fft.rfft((seg - seg.mean()) * w)
        P.append(np.abs(X) ** 2 / norm * 2)
    P = np.array(P)
    f = np.fft.rfftfreq(n, 1 / FS)
    if avg == "median":
        K = len(P)
        # median bias for chi2_2 (exponential): ln2 asymptotically; use exact series as scipy does
        from scipy.signal._spectral_py import _median_bias
        bias = _median_bias(K)
        psd = np.median(P, axis=0) / bias
    else:
        psd = P.mean(0)
    return (f, psd, P) if return_segs else (f, psd)

def continuum(psd, df, width=4.0):
    return median_filter(psd, size=int(width / df) | 1, mode="nearest")
