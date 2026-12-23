import numpy as np, pickle
from scipy.interpolate import CubicHermiteSpline
from mh import *
TR = pickle.load(open("q2_tracks.pkl", "rb"))
x, uf = prepare(other("L1")); trk = track("L1")
b = Bands(x, uf, trk, (1, 3, 4, 5, 6, 7, 9), bw=2.0)
for n in (5, 7, 9, 4, 6):
    i = b.harmonics.index(n); z, R = b.Z[i], b.R[i]; row = []
    for lab in ["123", "3", "1"]:
        T = TR["L1"][lab]; ph = CubicHermiteSpline(T["t"], T["phi"], 2 * np.pi * T["dfreq"])(b.t)
        c, fit, B = fit_one(z, ph, n, b.t, b.span, b.use, 64.0)
        row.append(f"{lab}: {np.mean(np.abs(z - fit)[b.use] ** 2) / R - 1:+.4f}")
    print(f"L1 held-out n={n} excess residual/sample:", "  ".join(row))
