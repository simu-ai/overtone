"""CV with 8 s held-out blocks (about the protected footprint) for the strong harmonics, knot spacing 32..512 s."""
import numpy as np
from overtone.models.mains.tracker import coupling_basis
from mh import *
rng = np.random.default_rng(2)
for ifo, HAR in (("H1", (1, 2, 3, 5)), ("L1", (1, 3, 5, 7))):
    trk = track(ifo); x, uf = prepare(other(ifo)); b = Bands(x, uf, trk, HAR, bw=2.0)
    blk = (b.t // 8).astype(int); folds = rng.permutation(blk.max() + 1)[blk] % 5
    for i, n in enumerate(HAR):
        y = b.Z[i] * np.exp(-1j * n * b.phi); R = b.R[i]; row = []
        for ks in (32., 64., 128., 256., 512.):
            B = coupling_basis(b.t, b.span, 0, ks); g = 0
            for k in range(5):
                tr = b.use & (folds != k); te = b.use & (folds == k)
                c, *_ = np.linalg.lstsq(B[tr], y[tr], rcond=None)
                g += (np.sum(np.abs(y[te] - B[te] @ c) ** 2)) / R / te.sum() * (te.sum())
            tot = b.use.sum()
            row.append(f"ks{int(ks)}: {g/tot - 1:+.3f}")
        print(ifo, n, "held-out excess residual per sample (noise units):", "  ".join(row))
