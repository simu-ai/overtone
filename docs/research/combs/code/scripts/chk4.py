import numpy as np
from wcv import *
from models import *
yw, u = get_white("H1"); cb = Comb("H1_16", yw, u); A = cb.amps(yw, u)
M = {k: cb.template(cb.coefs(A, u, k)) for k in ("cat", "sig")}
d = M["cat"] - M["sig"]
for fn, folds in (("cv16", folds_blocks(u)), ("win5", folds_windows(u))):
    for i, (_, te) in enumerate(folds):
        g = {k: np.sum(yw[te] ** 2) - np.sum((yw[te] - M[k][te]) ** 2) for k in M}
        print(fn, i, "cat-sig realized", round(g["cat"] - g["sig"], 1), "expected", round(-np.sum(d[te] ** 2) + 2*np.sum(M['cat'][te]*d[te]) - 0, 1) if False else round(np.sum(M['cat'][te]**2)-np.sum(M['sig'][te]**2),1), " cross 2<y-m_sig, d>", round(2 * np.sum((yw[te]-M['sig'][te]) * d[te]), 1))
