"""Memoryless two-tone mixing predicts |c(a,b)| = |c(a,-b)| (up to the coupling H(f)). Compare strain amplitudes
of strong sum lines with their difference partners, and test lattice preference."""
import numpy as np, pickle
from cl import *
s = pickle.load(open(SCR / "teeth_L1_0.1.pkl", "rb"))
f, a, nz, Z = s["f"], s["a"], s["noise"], s["Z"]
idx = {int(round(x * 10)): i for i, x in enumerate(f)}
strong = np.where(s["sig"] & (Z > 50))[0]
print("f_sum (a,b) |c| Z   |  f_diff |c| Z  upper(3sd)")
for i in strong:
    A, B = s["ab"][i]
    fd = abs(A * 22.7 - B * 25.6); j = idx.get(int(round(fd * 10)))
    if j is None: print(round(f[i], 1), (A, B), "diff below fmin", round(fd, 1)); continue
    print(f"{f[i]:7.1f} ({A},{B}) {abs(a[i]):.2e} {Z[i]:7.0f} | {fd:6.1f} {abs(a[j]):.2e} {Z[j]:5.1f} {np.sqrt(nz[j])*3:.1e}")
# lattice preference: fraction of significant vs all clean grid lines with a,b >= 0 and |a|+|b| <= f/20
ab = s["ab"]; nonneg = (ab[:, 0] >= 0) & (ab[:, 1] >= 0)
for lo, hi in [(15, 500), (500, 1000), (1000, 2000)]:
    sel = s["clean"] & (f >= lo) & (f < hi)
    print(f"{lo}-{hi} Hz: nonneg-lattice fraction: all clean {nonneg[sel].mean():.3f}, significant {nonneg[sel & s['sig']].mean():.3f} ({(sel & s['sig']).sum()} lines)")
