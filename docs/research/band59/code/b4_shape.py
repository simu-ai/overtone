"""Shape of the L1 57-60 Hz hump at 0.01 Hz: raw / residual / standard cleaning; mirror about 60 Hz; Lorentzian and
shelf fits on a log-linear floor; H1 at the same place. Also the 60 Hz grid-frequency histogram (test c)."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt
from scipy.ndimage import uniform_filter1d
z = np.load(SCR + "fine_psd.npz"); f = z["f"]
res = {}
for ifo in ("H1", "L1"):
    # standard cleaning (round-1 definition) on raw
    x = load(ifo, "raw")
    sos = butter(8, [15, 1900], btype="band", fs=FS, output="sos"); y = sosfiltfilt(sos, x)
    for f0 in (60, 120, 180):
        b, a = iirnotch(f0, 30, FS); y = filtfilt(b, a, y)
    ff, t, P = stft(y, 100.0, step=50.0); g = good(t, 50); s = (ff > 20) & (ff < 400)
    res[f"{ifo}_std_med"] = np.median(P[g][:, s], 0) / np.log(2)
np.savez(SCR + "fine_std.npz", **res)
for ifo in ("H1", "L1"):
    a = z[f"{ifo}_res_med"]
    ref_m = ((f >= 52) & (f < 57)) | ((f >= 61.5) & (f < 63.5))
    # log-linear floor from 52-57 and 61.5-63.5
    p = np.polyfit(f[ref_m], np.log(a[ref_m]), 1); F = np.exp(np.polyval(p, f))
    r = a / F
    sm = uniform_filter1d(r, 10)
    print(f"\n{ifo}: floor slope {p[0]*100:.1f} %/Hz.  ratio to floor in 0.1 Hz bins, 57-61 Hz (res / raw / std):")
    for lo in np.arange(57.0, 61.0, 0.1):
        m = (f >= lo) & (f < lo + 0.1)
        print(f"  {lo:5.1f} {r[m].mean():5.2f} {(z[f'{ifo}_raw_med'][m]/F[m]).mean():8.2f} {(res[f'{ifo}_std_med'][m]/F[m]).mean():5.2f}", end="\n" if round(lo*10)%4==3 else " |")
    # mirror test
    for nu0, nu1 in ((0.3, 0.7), (0.7, 1.0), (1.0, 1.3), (1.3, 1.7), (1.7, 2.5), (2.5, 3.0)):
        lo = ((f > 60 - nu1) & (f <= 60 - nu0)); hi = ((f >= 60 + nu0) & (f < 60 + nu1))
        print(f"  nu {nu0}-{nu1}: below {r[lo].mean():.2f}  above {r[hi].mean():.2f}")
    if ifo == "L1":
        m = (f > 56.5) & (f < 59.6)
        def lor(q):
            A, f0, gam, c = q
            return A / (1 + ((f[m] - f0) / gam) ** 2) + c
        q = least_squares(lambda q: (lor(q) - r[m]) / r[m].std(), [1, 58.7, .4, 1]).x
        chi = ((lor(q) - r[m]) ** 2).sum()
        print("Lorentzian: A %.2f f0 %.3f HWHM %.3f Hz -> Q %.0f ; offset %.2f ; rms resid %.3f" % (q[0], q[1], q[2], q[1] / (2 * q[2]), q[3], np.sqrt(chi / m.sum())))
        # asymmetric (two-sided) Lorentzian
        def alor(q):
            A, f0, gl, gh, c = q; g_ = np.where(f[m] < f0, gl, gh)
            return A / (1 + ((f[m] - f0) / g_) ** 2) + c
        q2 = least_squares(lambda q: (alor(q) - r[m]), [1, 58.7, .5, .2, 1], bounds=([0, 57, .01, .01, 0], [10, 59.5, 3, 3, 3])).x
        print("asym Lorentzian: A %.2f f0 %.3f HWHM low %.3f high %.3f off %.2f; rms resid %.3f" % (*q2, np.sqrt(((alor(q2) - r[m]) ** 2).mean())))
        # expected rms for chi2 with Welch: 100 s seg, 50% overlap, ~70 segs -> median estimator sd ~ 1.25/sqrt(70)
        print("noise rms of r per 0.01 Hz bin (61.5-63.5):", r[(f > 61.5) & (f < 63.5)].std())
        np.savez(SCR + "fits.npz", lor=q, alor=q2, floor=p)
