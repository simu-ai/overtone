"""Whitening + blocked cross-validation for comb models (whitened units: noise variance 1 per sample)."""
import numpy as np, pickle
from scipy.ndimage import median_filter
from scipy.signal import welch
from cl import *

def continuum_psd(y, use, seg=16.0):
    n = int(seg * FS); step = n // 2; w = np.hanning(n); norm = FS * (w ** 2).sum()
    tm = TM * FS; P = []
    for s in range(0, len(y) - n + 1, step):
        if s + n > tm - 30 * FS and s < tm + 30 * FS: continue
        if not use[s:s + n].all(): continue
        X = np.fft.rfft(y[s:s + n] * w); P.append(2 * np.abs(X) ** 2 / norm)
    from scipy.signal._spectral_py import _median_bias
    P = np.array(P); psd = np.median(P, 0) / _median_bias(len(P))
    f = np.fft.rfftfreq(n, 1 / FS)
    return f, psd, median_filter(psd, size=int(4.0 * seg) | 1, mode="nearest")

def whitener(ifo, y, use, flo=12.0):
    cache = SCR / f"white_{ifo}.npz"
    if cache.exists():
        z = np.load(cache); return z["f"], z["C"]
    f, psd, C = continuum_psd(y, use); np.savez(cache, f=f, C=C, psd=psd); return f, C

def apply_white(x, f, C, flo=12.0):
    X = np.fft.rfft(x); fh = np.fft.rfftfreq(len(x), 1 / FS)
    Ch = np.interp(fh, f, C)
    W = np.sqrt(2 / (FS * Ch)); W[fh < flo] = 0
    return np.fft.irfft(X * W, len(x))

def get_white(ifo):
    p = SCR / f"yw_{ifo}.npy"
    u = np.load(SCR / f"u_{ifo}.npy")
    if p.exists(): return np.load(p), u
    y = np.load(SCR / f"y_{ifo}.npy"); f, C = whitener(ifo, y, u)
    yw = apply_white(y, f, C); np.save(p, yw); return yw, u

def folds_blocks(use, block=16.0, nf=5, seed=0):
    b = (np.arange(N) / FS // block).astype(int)
    perm = np.random.default_rng(seed).permutation(b.max() + 1)
    lab = perm[b] % nf
    return [(use & (lab != k), use & (lab == k)) for k in range(nf)]

def folds_windows(use, win=5.0, fade=0.5, nwin=240, nf=4, seed=1):
    """nf folds, each holding out nwin/nf disjoint 5 s windows (training also loses +-fade around them)."""
    rng = np.random.default_rng(seed); starts = []
    usable = np.where(use)[0]
    while len(starts) < nwin:
        s = rng.integers(int(10 * FS), N - int(10 * FS))
        if not use[s:s + int(win * FS)].all(): continue
        if any(abs(s - q) < (win + 2 * fade + 1) * FS for q in starts): continue
        starts.append(s)
    out = []
    for k in range(nf):
        test = np.zeros(N, bool); train = use.copy()
        for s in starts[k::nf]:
            e = s + int(win * FS); test[s:e] = True
            train[max(0, s - int(fade * FS)):e + int(fade * FS)] = False
        out.append((train, test & use))
    return out

def cv(yw, folds, model):
    """model(yw, train) -> whitened template (length N). Returns total held-out gain and its sd."""
    G = 0.0; V = 0.0; per = []
    for train, test in folds:
        m = model(yw, train)
        g = np.sum(yw[test] ** 2) - np.sum((yw[test] - m[test]) ** 2)
        G += g; V += 4 * np.sum(m[test] ** 2); per.append(g)
    return G, np.sqrt(V), per

def cv_multi(yw, folds, models, ref):
    """All models on the same folds; gain per model and sd of (gain - gain[ref]) from the noise term."""
    names = list(models); G = {m: 0.0 for m in names}; V = {m: 0.0 for m in names}; VS = {m: 0.0 for m in names}
    for train, test in folds:
        M = {m: models[m](yw, train)[test] for m in names}; y = yw[test]
        for m in names:
            G[m] += np.sum(y ** 2) - np.sum((y - M[m]) ** 2)
            VS[m] += 4 * np.sum(M[m] ** 2)
            V[m] += 4 * np.sum((M[m] - M[ref]) ** 2)
    return {m: (G[m], np.sqrt(VS[m]), G[m] - G[ref], np.sqrt(V[m])) for m in names}
