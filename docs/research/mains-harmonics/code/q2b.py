import numpy as np, pickle
from scipy.interpolate import CubicHermiteSpline
from overtone.models.mains.tracker import coupling_basis
from mh import *
TR = pickle.load(open("q2_tracks.pkl", "rb"))
def hp(dp, t, u, ks=64.0):
    B = coupling_basis(t, (t[0], t[-1]), 0, ks)
    c, *_ = np.linalg.lstsq(B[u], dp[u], rcond=None)
    return dp - B @ c
print("== pairwise phase consistency (64 s spline removed, as the couplings absorb it)")
for ifo, pairs in {"L1": [("1", "3"), ("5", "3"), ("1", "5"), ("35", "1"), ("123", "12345679")],
                   "H1": [("12", "123"), ("123", "123579")]}.items():
    T = TR[ifo]
    for a, b in pairs:
        A, Bt = T[a], T[b]; u = A["use"] & Bt["use"]
        dp = hp(A["phi"] - Bt["phi"], A["t"], u)
        exp = np.sqrt(np.median(A["phi_std"][u]) ** 2 + np.median(Bt["phi_std"][u]) ** 2)
        print(f"{ifo} phi[{a}] - phi[{b}]: rms {np.std(dp[u]):.4f} rad;  sqrt(sA^2+sB^2) {exp:.4f}")
print("== held-out harmonic: excess residual per sample (noise units) after coupling refit (ks64) with each phase")
for ifo, tests in {"L1": [(5, ["123", "1234679"]), (3, ["12", "1245679"]), (1, ["3", "35"]), (4, ["123", "1235"]), (7, ["123", "1235"])],
                   "H1": [(3, ["12", "12579"]), (5, ["123", "1237916"]), (7, ["123", "1235"]), (9, ["123", "1235"])]}.items():
    x, uf = prepare(other(ifo))
    trk = track(ifo)
    ns = sorted({n for n, _ in tests})
    b = Bands(x, uf, trk, ns, bw=2.0)
    for n, labs in tests:
        i = ns.index(n); z, R = b.Z[i], b.R[i]
        row = []
        for lab in labs + ["run"]:
            if lab == "run":
                ph = trk.phase_at(b.t)
            else:
                T = TR[ifo][lab]; ph = CubicHermiteSpline(T["t"], T["phi"], 2 * np.pi * T["dfreq"])(b.t)
            for ks in (64.0, 512.0):
                c, fit, B = fit_one(z, ph, n, b.t, b.span, b.use, ks)
                ex = np.mean(np.abs(z - fit)[b.use] ** 2) / R - 1
                row.append(f"{lab}/ks{int(ks)}: {ex:+.4f}")
        print(f"{ifo} n={n}: ", "  ".join(row))
