"""Do heavy tails bias the ML hyperparameters? Refit the low-frequency stochastic lines with the 1 % most
outlying envelope samples (|y - smoothed|^2 / R, plus +-2 samples) treated as missing, and compare
centre / width / power / R and the held-out removal."""
import pickle
import numpy as np
from r2common import *
from s1_clusters import guard_miss, heldout
from s2_run import work_spectrum, cluster_input, env_gain
from resonance.fit import fit_cluster, smooth

import sys
SETS = {"H1": (27.562, 28.211, 40.930, 46.094), "L1": (27.891,)}
for ifo, fcs in [(i, SETS[i]) for i in (sys.argv[1:] or SETS)]:
    st = pickle.load(open(SCR + f"cache/run_{ifo}.pkl", "rb"))
    Xw = work_spectrum(ifo, np.load(SCR + f"cache/template_{ifo}_sweep1.npy"))
    for fc in fcs:
        c = min(st["clusters"], key=lambda c: abs(c["fc"] - fc))
        r = st[("kinds", c["j0"])]
        y = cluster_input(Xw, st[("Z", 1)].get(c["j0"]), c, ifo)
        t = np.arange(len(y)) / c["fsd"]
        miss = guard_miss(t, c["fsd"])
        f0 = r["prod"]["L"]
        s, V, ll, _ = smooth(f0, y, miss)
        z = np.abs(y - s) ** 2 / f0.R
        z[miss] = 0
        thr = np.quantile(z[~miss], 0.99)
        bad = np.convolve(z > thr, np.ones(5), "same") > 0
        # tail check: Exp(1) would give P(z > 10) = 4.5e-5
        print(ifo, round(c["fc"], 3), f"P(z>10) = {np.mean(z[~miss] > 10):.2e}, max z {z.max():.1f}")
        f1 = fit_cluster(y, miss | bad, c["fsd"], T, f0.nu, "L", gamma0=f0.gamma, power0=f0.power, R_expected=c["fsd"])
        gap, score = heldout(t, c["fsd"])
        out = []
        for f, m in ((f0, miss), (f1, miss | bad)):
            fh = fit_cluster(y, m | gap, c["fsd"], T, f.nu, "L", gamma0=f.gamma, power0=f.power, R_expected=c["fsd"])
            sh, *_ = smooth(fh, y, m | gap)
            sc = score & ~miss
            out.append(np.mean(np.abs(y[sc] - sh[sc]) ** 2) - f0.R)
        for nm, f in (("all", f0), ("trimmed", f1)):
            print(f"   {nm:8s} nu {np.round(f.nu + c['fc'], 4)} FWHM mHz {np.round(1e3 * f.gamma, 2)} power {np.round(f.power, 2)} R {f.R:.3f}")
        print(f"   held-out residual excess (Hz-eq): all {out[0]:.3f}, trimmed {out[1]:.3f}")
