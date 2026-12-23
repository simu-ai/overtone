import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
out = {}
for ifo in ("H1", "L1"):
    f, t, P = cells(load(ifo, "res"), 64.0)
    out[ifo] = smooth_psd(P, f, good_cols(t, 64.0))
out["f"] = f
np.savez(SCR + "cache/psd_smooth.npz", **out)
