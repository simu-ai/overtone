"""Q3: fraction of a fixed comb tooth at exactly 60n Hz that a tracked-phase mains harmonic would absorb,
per coupling basis (projection of the constant onto span{B_j e^{i n phi}})."""
import numpy as np, pickle
from overtone.models.mains.tracker import coupling_basis
from mh import *
out = {}
for ifo in ["H1", "L1"]:
    trk = track(ifo); x, uf = prepare(other(ifo))
    b = Bands(x, uf, trk, (1,), bw=2.0); u = b.use
    for n in (4, 8, 12, 16, 20):
        row = []
        for nm, o, ks in (("const", 0, None), ("leg2", 2, None), ("ks1920", 0, 1920.), ("ks512", 0, 512.), ("ks256", 0, 256.), ("ks64", 0, 64.)):
            B = coupling_basis(b.t, b.span, o, ks) * np.exp(1j * n * b.phi)[:, None]
            one = np.ones(u.sum(), complex)
            c, *_ = np.linalg.lstsq(B[u], one, rcond=None)
            frac = np.sum(np.abs(B[u] @ c) ** 2) / u.sum()
            row.append((nm, frac)); out[(ifo, n, nm)] = frac
        print(ifo, n, "  ".join(f"{nm}: {f:.2e}" for nm, f in row))
pickle.dump(out, open("q3_absorb.pkl", "wb"))
