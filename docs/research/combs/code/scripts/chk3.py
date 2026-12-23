"""Expected held-out gain per tooth set from full-data amplitudes, by held-out set (cv16 vs win5)."""
import numpy as np
from wcv import *
from models import *
yw, u = get_white("H1"); cb = Comb("H1_16", yw, u)
A = cb.amps(yw, u)
for kind in ("cat", "sig", "all"):
    C = cb.coefs(A, u, kind)[0]
    m = cb.template([C])
    for fn, folds in (("cv16", folds_blocks(u)), ("win5", folds_windows(u))):
        test = np.zeros(N, bool)
        for _, te in folds: test |= te
        print(kind, fn, "n_test", test.sum() / FS, "sum m^2 on test", round(np.sum(m[test] ** 2), 1), "per s", round(np.sum(m[test] ** 2) / test.sum() * FS, 2))
