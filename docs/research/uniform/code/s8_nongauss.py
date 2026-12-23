"""Non-Gaussianity and non-stationarity of the line-free residual: Lomax (Gaussian scale mixture = complex
Student-t) vs Exp(1) by ML on 4 s cells, before and after per-column (time-varying) whitening; band-power time
variance vs null; correlation with g(t); a transient list."""
import sys
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr, gamma as G
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *

gz = np.load(SCR + "cache/run_v02.npz")


def lomax_ll(x, alpha):
    b = alpha - 1
    return np.sum(np.log(alpha) + alpha * np.log(b) - (alpha + 1) * np.log(b + x))


def fit_lomax(x):
    r = minimize_scalar(lambda la: -lomax_ll(x, np.exp(la) + 1), bounds=(np.log(0.05), np.log(1e5)), method="bounded")
    a = np.exp(r.x) + 1
    return a, lomax_ll(x, a) - np.sum(-x)


rows = []
for ifo in ("H1", "L1"):
    for name in ("res", "null", "raw", "standard"):
        if name == "null" and ifo == "L1":
            continue
        if name == "res":
            x = load(ifo, "res")
        elif name == "raw":
            x = load(ifo, "raw")
        elif name == "standard":
            x = standard_clean(load(ifo, "raw"), ifo)
        else:
            f1, t1, P1 = cells(load(ifo, "res"), 64.0)
            S1 = smooth_psd(P1, f1, good_cols(t1, 64.0))
            n = len(x)
            x = coloured_noise(np.interp(np.fft.rfftfreq(n, 1 / FS), f1, S1), n, seed=7)
        f, t, Z = normalised(x, 4.0)
        m = Z.mean(0)
        line = m > 1.3                                   # hour-mean excess at 0.25 Hz (null sd 0.033)
        line = line | np.roll(line, 1) | np.roll(line, -1)
        tt = t
        for band in BANDS + [(1100, 1400)]:
            k = (f >= band[0]) & (f < band[1]) & ~line
            z = Z[:, k]
            a1, dll1 = fit_lomax(z.ravel())
            B = np.median(z, axis=1) / np.log(2)           # robust per-column level
            zc = z / B[:, None]
            a2, dll2 = fit_lomax(zc.ravel())
            Rw = np.median(z, axis=0) / np.log(2)          # per-bin (fine) time-independent level
            zr = z / Rw[None, :]
            a3, dll3 = fit_lomax(zr.ravel())
            zrc = zr / (np.median(zr, axis=1) / np.log(2))[:, None]
            a4, dll4 = fit_lomax(zrc.ravel())
            # band-power non-stationarity at 64 s (16 columns): variance of the mean level vs Gamma expectation
            nb = len(B) // 16
            Bm = z[: nb * 16].reshape(nb, 16, -1).mean(axis=(1, 2))
            var_exp = 1.0 / (16 * k.sum())                  # if cells were iid Exp(1)
            # transients: columns whose band mean exceeds the Gamma(nbins) 1e-4 point
            col = z.mean(1)
            thr = 1 + 6 * np.sqrt(2.0 / k.sum())          # 6 sigma; Hann-correlated bins double the variance
            glitch = tt[col > thr]
            g = np.interp((np.arange(nb) + 0.5) * 64, gz[f"{ifo}_g_t"], gz[f"{ifo}_g"])
            rho, p = spearmanr(Bm, g)
            r = dict(ifo=ifo, data=name, band=f"{band[0]}-{band[1]}", nbins=int(k.sum()), alpha=a1, dLL=dll1,
                     alpha_colnorm=a2, dLL_colnorm=dll2, alpha_rownorm=a3, dLL_rownorm=dll3, alpha_rowcol=a4, dLL_rowcol=dll4, frac_masked=1 - k.sum() / ((f >= band[0]) & (f < band[1])).sum(),
                     var64_ratio=np.var(Bm) / var_exp, B_rms_pct=100 * np.std(Bm), rho_g=rho, p_g=p,
                     n_glitch_cols=len(glitch), glitch_t=",".join(f"{v:.0f}" for v in glitch[:40]))
            rows.append(r)
            print({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in r.items()}, flush=True)
import pandas as pd
pd.DataFrame(rows).to_csv(SCR + "cache/s8_nongauss.csv", index=False)
