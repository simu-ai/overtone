"""Zoom on 54-62 Hz (and 178-181 Hz): hour-mean normalised profile at 1/64 Hz, median-based too, per ifo and stage."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *

for ifo in ("H1", "L1"):
    for what in ("raw", "res"):
        x = load(ifo, what)
        f, t, Z = normalised(x, 64.0, smooth_hz=4.0)
        for lo, hi in ((56, 64), (176, 184)):
            k = (f >= lo) & (f <= hi)
            m = Z[:, k].mean(0); r = np.median(Z[:, k], 0) / np.log(2)
            idx = np.flatnonzero(m > 1.75)
            print(ifo, what, lo, hi, "sig bins:", " ".join(f"{f[k][i]:.3f}:{m[i]:.1f}/{r[i]:.1f}" for i in idx))
        if what == "res":
            np.savez(SCR + f"cache/z64_{ifo}.npz", f=f[(f >= 15) & (f < 400)], t=t, Z=Z[:, (f >= 15) & (f < 400)].astype(np.float32))
