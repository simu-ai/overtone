"""(PSD stored in units of 1e-46 /Hz.) 64 s / 16 s spectrograms of the residual 45-125 Hz; band powers of the L1 humps over time; their correlations."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from scipy.stats import spearmanr
out = {}
for ifo in ("H1", "L1"):
    for sec in (64.0, 16.0, 4.0):
        x = load(ifo, "res")
        f, t, P = stft(x, sec)
        sel = (f > 0.1) & (f < 400)
        out[f"{ifo}_{int(sec)}"] = (P[:, sel] * 1e46).astype(np.float32); out[f"f{int(sec)}"] = f[sel]; out[f"t{int(sec)}"] = t
np.savez(SCR + "spec.npz", **out)
