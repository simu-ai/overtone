"""Part 2d: a slowly time-varying PSD S(t, f) = S0(f) exp(g_b(t)) for whitening, and how much of round 1's
non-stationarity metric it absorbs.

Cells: 4 s Hann STFT normalised by the round-1 time-independent PSD S0 (4 Hz running median of time-median/ln2).
Line mask as round 1 (hour-mean > 1.3, +-1 bin). Per sub-band b (12 log-spaced bands, 15-300 Hz) the column level
L_b(t) = median over line-free bins / ln2 (robust); log L_b(t) is fitted by a cubic B-spline in time (knots every
``KNOT`` s) with Huber IRLS, using only columns more than 30 s from the merger (the spline in-paints the window).
g(t, f) is linear in log f between band centres.

Metrics (round-1 definitions, s8_nongauss.py): U2 = variance of the 64 s band power (16 cells x line-free bins)
over its iid-Exp(1) expectation, for 15-60 and 60-300 Hz; band-power rms at 64 s; Lomax alpha / dlnL on the raw
cells (no row/column normalisation). Held-out: spline fitted on even 64 s blocks only, U2 evaluated on odd blocks.
Null: coloured Gaussian noise with S0, through the same pipeline (fit included)."""
import sys

import numpy as np
from scipy.interpolate import BSpline

sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, __file__.rsplit("/", 3)[0] + "/uniform/code")
from r2b import SCR, TC, FS, get  # noqa
import common as c1                # round-1 helpers (cells, smooth_psd, coloured_noise)

KNOT = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].replace(".", "").isdigit() else 300.0
EDGES = np.array([15, 20, 25, 30, 40, 50, 60, 80, 100, 130, 170, 220, 300.0])
BANDS = ((15, 60), (60, 300))


def lomax_ll(x, alpha):
    b = alpha - 1
    return np.sum(np.log(alpha) + alpha * np.log(b) - (alpha + 1) * np.log(b + x))


def fit_lomax(x):
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda la: -lomax_ll(x, np.exp(la) + 1), bounds=(np.log(0.05), np.log(1e5)), method="bounded")
    a = np.exp(r.x) + 1
    return a, lomax_ll(x, a) - np.sum(-x)


def spline_basis(t, T, knot=KNOT):
    nk = max(1, int(round(T / knot)))
    kn = np.r_[[0.0] * 3, np.linspace(0, T, nk + 1), [T] * 3]
    return BSpline.design_matrix(np.clip(t, 0, T), kn, 3).toarray()


def huber_fit(B, y, w0, c=1.345, it=20):
    w = w0.astype(float).copy()
    for _ in range(it):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(B * sw[:, None], y * sw, rcond=None)
        r = y - B @ coef
        s = 1.4826 * np.median(np.abs(r[w0 > 0])) + 1e-12
        u = np.abs(r) / (c * s)
        w = w0 * np.where(u <= 1, 1.0, 1 / np.maximum(u, 1e-12))
    return coef


def tv_level(f, t, Z, line, fitcols, T=3840.0):
    """g(t, f) (log level) for every frequency bin from per-band robust splines. Returns G[t, f] (zeros outside 15-300)."""
    B = spline_basis(t, T)
    cen, gs = [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        k = (f >= lo) & (f < hi) & ~line
        L = np.median(Z[:, k], axis=1) / np.log(2)
        y = np.log(L)
        coef = huber_fit(B, y, fitcols)
        cen.append(np.sqrt(lo * hi)); gs.append(B @ coef)
    gs = np.array(gs)                         # (bands, t)
    G = np.zeros_like(Z)
    kk = (f >= EDGES[0]) & (f < EDGES[-1])
    lf = np.log(f[kk])
    lc = np.log(cen)
    for i in range(len(t)):
        G[i, kk] = np.interp(lf, lc, gs[:, i])
    return G


def u2(f, Z, line, band, cols):
    k = (f >= band[0]) & (f < band[1]) & ~line
    z = Z[:, k]
    idx = np.flatnonzero(cols)
    blocks = idx[: len(idx) // 16 * 16].reshape(-1, 16)
    Bm = np.array([z[b].mean() for b in blocks])
    return np.var(Bm) * 16 * k.sum(), 100 * np.std(Bm)


def analyse(x, label):
    f, t, P = c1.cells(x, 4.0)
    good = c1.good_cols(t, 4.0)
    S0 = c1.smooth_psd(P, f, good)
    S0[S0 <= 0] = np.inf
    Z = P / S0
    m = Z[good].mean(0)
    line = m > 1.3
    line = line | np.roll(line, 1) | np.roll(line, -1)
    far = np.abs(t - TC) > 32                  # columns used for fitting (merger +-30 s and the window excluded)
    blk = (t // 64).astype(int)
    even, odd = far & (blk % 2 == 0), far & (blk % 2 == 1)
    G = tv_level(f, t, Z, line, far)
    Ge = tv_level(f, t, Z, line, even)
    Zt, Ze = Z / np.exp(G), Z / np.exp(Ge)
    rows = []
    for band in BANDS:
        k = (f >= band[0]) & (f < band[1]) & ~line
        b0, r0 = u2(f, Z, line, band, far)
        b1, r1 = u2(f, Zt, line, band, far)
        bo0, _ = u2(f, Z, line, band, odd)
        bo1, ro1 = u2(f, Ze, line, band, odd)
        a0, d0 = fit_lomax(Z[far][:, k].ravel())
        a1, d1 = fit_lomax(Zt[far][:, k].ravel())
        # linear drift of the line-free band power over the hour (64 s means)
        rows.append(dict(label=label, band=band, U2=b0, U2_tv=b1, U2_odd=bo0, U2_tv_heldout=bo1, rms=r0, rms_tv=r1,
                         rms_tv_heldout=ro1, alpha=a0, dLL=d0, alpha_tv=a1, dLL_tv=d1))
        print({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in rows[-1].items()}, flush=True)
    return rows, (f, t, Z, G, line)


if __name__ == "__main__":
    out = {}
    for ifo in ("H1", "L1"):
        x = get(ifo, "res")
        rows, (f, t, Z, G, line) = analyse(x, f"{ifo} residual")
        kk = (f >= 15) & (f < 300)
        if KNOT == 300.0:
          np.savez(SCR + f"cache/tvpsd_{ifo}.npz", f=f[kk], t=t, G=G[:, kk].astype(np.float32),
                 Z=Z[:, kk].astype(np.float32), line=line[kk])
        n = len(x)
        f1, t1, P1 = c1.cells(x, 64.0)
        S1 = c1.smooth_psd(P1, f1, c1.good_cols(t1, 64.0))
        xn = c1.coloured_noise(np.interp(np.fft.rfftfreq(n, 1 / FS), f1, S1), n, seed=11)
        analyse(xn, f"{ifo} null")
