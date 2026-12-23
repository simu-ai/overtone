"""Blocked 5-fold cross-validation of the coupling basis per harmonic, with tracked phase and nulls."""
import numpy as np, pickle, time
from mh import *
HAR = tuple(range(1, 21))
BASES = [("const", 0, None), ("leg2", 2, None), ("ks1920", 0, 1920.), ("ks960", 0, 960.), ("ks512", 0, 512.),
         ("ks256", 0, 256.), ("ks128", 0, 128.), ("ks64", 0, 64.), ("ks32", 0, 32.), ("ks16", 0, 16.)]
rng = np.random.default_rng(1)

def cv_gain(y, Bm, use, folds, R):
    g = 0.0
    for k in range(folds.max() + 1):
        tr = use & (folds != k); te = use & (folds == k)
        c, *_ = np.linalg.lstsq(Bm[tr], y[tr], rcond=None)
        yh = Bm[te] @ c
        g += (np.sum(np.abs(y[te]) ** 2) - np.sum(np.abs(y[te] - yh) ** 2)) / (R / 2)
    return g

res = {}
for ifo in ["H1", "L1"]:
    t0 = time.time()
    trk = track(ifo)
    x, uf = prepare(other(ifo))
    b = Bands(x, uf, trk, HAR, bw=2.0)
    blk = (b.t // 16).astype(int); folds = rng.permutation(blk.max() + 1)[blk] % 5
    basis = {nm: coupling_basis(b.t, b.span, o, ks) for nm, o, ks in BASES}
    lags = np.linspace(300, 3300, 6)
    phl = [trk.phase_at((b.t + L) % DUR) for L in lags]
    out = {}
    for i, n in enumerate(HAR):
        z, R = b.Z[i], b.R[i]
        row = {}
        for nm, Bm in basis.items():
            g = cv_gain(z * np.exp(-1j * n * b.phi), Bm, b.use, folds, R)
            gl = [cv_gain(z * np.exp(-1j * n * p), Bm, b.use, folds, R) for p in phl]
            go = [cv_gain(nz * np.exp(-1j * n * b.phi), Bm, b.use, folds, R) for nz in b.noise[i]]
            gf = cv_gain(z, Bm, b.use, folds, R)
            row[nm] = dict(tracked=g, lag_max=max(gl), lag_med=np.median(gl), off_max=max(go), fixed=gf)
        best = max(row, key=lambda k: row[k]["tracked"])
        out[n] = dict(row=row, best=best, R=R)
        r = row[best]
        print(f"{ifo} n={n:2d} best {best:7s} cv {r['tracked']:10.1f}  null(lag max {r['lag_max']:8.1f}, off max {r['off_max']:7.1f}, fixed {r['fixed']:8.1f}) | ks64 {row['ks64']['tracked']:9.1f} const {row['const']['tracked']:9.1f}", flush=True)
    res[ifo] = out
    print(ifo, "time", time.time() - t0)
pickle.dump(res, open("s2_cv.pkl", "wb"))
