"""(1) stability of the 0.21 Hz modulation: peak frequency of the AM (I) spectrum in 480 s blocks;
(2) deterministic sideband model (fixed Omega, carrier-locked, slowly varying amplitudes) by blocked CV;
(3) is the 0.21 Hz AM on 180/300 Hz (same in-phase analysis)."""
import numpy as np, pickle
from scipy.signal import welch as sw
from scipy.optimize import curve_fit
from overtone.models.mains.tracker import coupling_basis
from mh import *
Q = pickle.load(open("q4_mod.pkl", "rb"))
d = Q["L1"]; t, m, u = d["t"], d["m"], d["use"]
I = np.where(u, m.real, 0.0)
lor = lambda f, A, f0, g, c: A * g ** 2 / ((f - f0) ** 2 + g ** 2) + c
print("== 480 s blocks: AM spectral peak (Lorentzian fit 0.05-0.6 Hz)")
pk = []
for k in range(8):
    sl = slice(k * 960, (k + 1) * 960)
    f, p = sw(I[sl], 2.0, nperseg=128)
    s = (f > 0.05) & (f < 0.6)
    try:
        popt, pc = curve_fit(lor, f[s], p[s], p0=[p[s].max(), 0.21, 0.03, np.median(p[s])], maxfev=20000)
        pk.append(popt); print(f"block {k}: f0 {popt[1]:.3f} +- {np.sqrt(pc[1,1]):.3f} Hz, HWHM {abs(popt[2])*1e3:.0f} mHz, peak/floor {popt[0]/popt[3]:.1f}")
    except Exception as e:
        print(k, e)
pk = np.array(pk); print("f0 mean %.4f std %.4f; HWHM mean %.1f mHz" % (pk[:, 1].mean(), pk[:, 1].std(), 1e3 * np.abs(pk[:, 2]).mean()))
# rms modulation per block (0.15-0.3 Hz band power of I minus floor)
print("== deterministic sidebands, carrier-locked, fixed Omega=2pi*0.2103: blocked 5-fold CV gain (noise units)")
rng = np.random.default_rng(1); blk = (t // 16).astype(int); folds = rng.permutation(blk.max() + 1)[blk] % 5
a = d["a"]; R = 2 * d["s2"] * np.abs(a) ** 2   # complex noise var of y1
y = (m * a)   # residual of the carrier in the demodulated frame
for ks in (None, 512.0, 128.0, 64.0, 16.0):
    B = coupling_basis(t, d["span"], 0, ks)
    for Om in (0.2103, 0.2173):
        E = np.exp(2j * np.pi * Om * t)
        A = np.c_[(a[:, None] * B) * E[:, None], (a[:, None] * B) * np.conj(E)[:, None]]
        g = 0
        for kf in range(5):
            tr = u & (folds != kf); te = u & (folds == kf)
            c, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
            g += (np.sum(np.abs(y[te]) ** 2) - np.sum(np.abs(y[te] - A[te] @ c) ** 2)) / np.median(R[u] / 2)
        print(f"  ks {ks}: Omega {Om}: CV gain {g:9.1f}   (params {2*A.shape[1]})")
