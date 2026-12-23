"""Uniformity metric on normalised spectrogram cells (4 s x 0.25 Hz and 64 s x 1/64 Hz), per ifo, band, variant,
with a Gaussian null from coloured-noise simulations through the identical pipeline."""
import sys, json
import numpy as np
from scipy import ndimage
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *

THR = (5.0, 10.0, 20.0)


def ad_exp1(z):
    z = np.sort(z)
    n = len(z)
    F = -np.expm1(-z)
    lnF = np.log(np.clip(F, 1e-300, None))
    ln1mF = -z[::-1]
    i = np.arange(1, n + 1)
    return -n - np.mean((2 * i - 1) * (lnF + ln1mF))


def ks_exp1(z):
    z = np.sort(z)
    n = len(z)
    F = -np.expm1(-z)
    return max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(n) / n))


def stats(f, Z, band, seconds):
    k = (f >= band[0]) & (f < band[1])
    z = Z[:, k]
    flat = z.ravel()
    out = {"n": int(flat.size), "mean": float(flat.mean()), "median_over_ln2": float(np.median(flat) / np.log(2))}
    for th in THR:
        out[f"frac>{th:g}/exp"] = float(np.mean(flat > th) / np.exp(-th))
    sub = flat if flat.size < 400000 else flat[:: flat.size // 400000 + 1]
    out["KS_D"] = float(ks_exp1(sub)); out["KS_n"] = int(sub.size)
    out["AD"] = float(ad_exp1(sub))
    B = z.mean(axis=1)                                   # band power per time column
    out["Bvar"] = float(np.var(B))
    mad = np.median(np.abs(B - np.median(B))) * 1.4826
    out["Bmad2"] = float(mad ** 2)
    # clusters of cells > 4 (8-connectivity); excess energy sum(z-1) over cluster
    lab, nlab = ndimage.label(z > 4.0, structure=np.ones((3, 3)))
    if nlab:
        sizes = ndimage.sum(np.ones_like(z), lab, index=np.arange(1, nlab + 1))
        energy = ndimage.sum(z - 1, lab, index=np.arange(1, nlab + 1))
    else:
        sizes = energy = np.zeros(0)
    out["clusters"] = int(nlab)
    out["sizes"] = sizes
    out["energy"] = energy
    out["fexcess_Hz"] = float(np.sum(z.mean(axis=0) - 1) * (f[1] - f[0]))   # hour-mean whitened excess, Hz-equiv.
    return out


def main():
    res = {}
    for ifo in ("H1", "L1"):
        variants = {"raw": load(ifo, "raw"), "residual": load(ifo, "res")}
        variants["standard"] = standard_clean(variants["raw"], ifo)
        n = len(variants["raw"])
        # null: coloured Gaussian noise with the residual's smooth PSD at full resolution
        f1, t1, P1 = cells(variants["residual"], 64.0)
        S1 = smooth_psd(P1, f1, good_cols(t1, 64.0))
        fN = np.fft.rfftfreq(n, 1 / FS)
        SN = np.interp(fN, f1, S1)
        for s in range(3):
            variants[f"null{s}"] = coloured_noise(SN, n, seed=100 + s)
        for name, x in variants.items():
            for sec in (4.0, 64.0):
                f, t, Z = normalised(x, sec)
                for band in BANDS:
                    r = stats(f, Z, band, sec)
                    res[(ifo, name, sec, band)] = r
                    print(ifo, name, sec, band, {k: (round(v, 4) if isinstance(v, float) else v)
                                                 for k, v in r.items() if k not in ("sizes", "energy")}, flush=True)
    np.save(SCR + "cache/s1_metric.npy", res, allow_pickle=True)


if __name__ == "__main__":
    main()
