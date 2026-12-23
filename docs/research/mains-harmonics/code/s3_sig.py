"""Significance per harmonic with a low-dof coupling (Legendre order 0 and 2): dchi2 with the tracked phase
vs an empirical null of 60 circular lags of the tracked phase + 6 offset bands (tracked phase)."""
import numpy as np, pickle
from scipy.stats import chi2
from mh import *
HAR = tuple(range(1, 21))
res = {}
for ifo in ["H1", "L1"]:
    trk = track(ifo); x, uf = prepare(other(ifo))
    b = Bands(x, uf, trk, HAR, bw=2.0)
    lags = np.linspace(60, 3780, 60)
    phl = [trk.phase_at((b.t + L) % DUR) for L in lags]
    rows = []
    for i, n in enumerate(HAR):
        z, R = b.Z[i], b.R[i]
        row = dict(n=n)
        for order in (0, 2):
            st = lambda zz, ph: dchi2(zz, fit_one(zz, ph, n, b.t, b.span, b.use, None, order)[1], R, b.use)
            obs = st(z, b.phi); fixed = st(z, 0 * b.phi)
            null = np.array([st(z, p) for p in phl] + [st(nz, b.phi) for nz in b.noise[i]])
            dof = 2 * (order + 1)
            row[f"obs{order}"] = obs; row[f"fixed{order}"] = fixed
            row[f"null_med{order}"] = np.median(null); row[f"null_max{order}"] = null.max()
            row[f"p_emp{order}"] = (1 + np.sum(null >= obs)) / (1 + len(null))
            row[f"p_chi2{order}"] = chi2.sf(obs, dof)
            row[f"p_fixed_chi2{order}"] = chi2.sf(fixed, dof)
        rows.append(row)
        print(f"{ifo} n={n:2d} L0: obs {row['obs0']:10.1f} fixed {row['fixed0']:8.1f} null med/max {row['null_med0']:5.1f}/{row['null_max0']:6.1f} p_chi2 {row['p_chi20']:.1e} | L2: obs {row['obs2']:10.1f} null med/max {row['null_med2']:5.1f}/{row['null_max2']:6.1f} p_chi2 {row['p_chi22']:.1e}", flush=True)
    res[ifo] = rows
pickle.dump(res, open("s3_sig.pkl", "wb"))
