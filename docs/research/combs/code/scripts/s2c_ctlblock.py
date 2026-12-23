"""Calibrate the block chi2: same statistic on control frequencies (comb shifted by 0.37 and 0.61 spacing)."""
import numpy as np, pickle, sys
from s1_teeth import *
from s2_drift import blocks
name = sys.argv[1]; ifo, D, d, fmin, fam = COMBS[name]
r = pickle.load(open(SCR / f"drift_{name}_16.pkl", "rb")); y, u = get_prep(ifo)
fl, fh = r["f"].min(), r["f"].max()
for fr in (0.37, 0.61):
    dd = r["d"] + fr * r["D"]
    s = teeth_stats(y, u, r["D"], dd, fmin, fmax=fh + 2)
    sel = (s["f"] >= fl) & (s["f"] <= fh) & clean_mask(ifo, s["f"], fam)
    ks = s["k"][sel]
    tb, A, nu = blocks(y, u, 1 / r["D"], dd, 16, fh + 2)
    a0, _, _ = comb_amps(y, u, 1 / r["D"], dd, fh + 2)
    nb = s["noise"][sel] * (u.sum() / nu)[:, None]
    chi = (np.abs(A[:, ks] - a0[ks]) ** 2 / nb).sum()
    print(name, "control", fr, ": teeth", len(ks), "block chi2", round(chi), "expected", 16 * len(ks), "ratio", round(chi / (16 * len(ks)), 2))
