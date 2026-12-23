"""L1 60 Hz: effect of the AM/PM smoother template (in-sample, outside the window) on line excess, plus local-floor measure."""
import numpy as np, pickle
from scipy.interpolate import CubicSpline
from mh import *
Q = pickle.load(open("q4_mod.pkl", "rb"))
d = Q["L1"]; trk = track("L1")
tt = np.arange(N) / FS
def corr(parts):
    mh = sum((d[p]["mhat"] * (1 if p == "I" else 1j)) for p in parts)
    z = d["a"] * mh                                    # extra baseband (demodulated frame)
    zr = CubicSpline(d["t"], z.real)(tt) + 1j * CubicSpline(d["t"], z.imag)(tt)
    out = np.empty(N)
    for s in range(0, N, 1 << 21):
        sl = slice(s, s + (1 << 21)); ph = trk.phase_at(tt[sl]) + 2 * np.pi * 60 * tt[sl]
        out[sl] = np.real(zr[sl] * np.exp(1j * ph))
    return out
base = other("L1") - tmpl("mains", "L1") - np.load("T_new_L1.npy")
res = {}
for lab, x in (("current+harm", base), ("+AM (I) smoother", base - corr("I")), ("+AM+PM smoother", base - corr("IQ"))):
    f, p = welch(x, 16.0); f64, p64 = welch(x, 64.0)
    on = np.abs(f - 60) < 0.15
    loc = ((f > 59.35) & (f < 59.65)) | ((f > 60.35) & (f < 60.65))
    on64 = np.abs(f64 - 60) < 0.3; loc64 = ((f64 > 59.4) & (f64 < 59.65)) | ((f64 > 60.35) & (f64 < 60.6))
    sb = (np.abs(f64 - 60.21) < 0.05) | (np.abs(f64 - 59.79) < 0.05)
    print(f"{lab:22s} line excess (1-3 Hz floor) {line_excess(f, p, 60):.2f};  vs local floor 59.35-59.65/60.35-60.65: {p[on].mean()/np.median(p[loc]):.2f};  "
          f"sidebands (64 s, +-50 mHz) / local floor {p64[sb].mean()/np.median(p64[loc64]):.2f}")
    res[lab] = (f64, p64)
pickle.dump(res, open("q4c.pkl", "wb"))
