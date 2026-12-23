"""When are the mains residues episodic? Block excess (16 s) at n*60 vs the tracker state."""
import sys, pickle
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
st = pickle.load(open(SCR + "cache/states.pkl", "rb"))
for ifo, f0, n in (("H1", 60, 1), ("H1", 120, 2), ("L1", 180, 3), ("L1", 60, 1)):
    z = np.load(SCR + f"cache/bb_{ifo}_{f0}.npz")
    blk, gb = z["blk"], z["gb"]
    tb = (np.arange(len(blk)) + 0.5) * 16
    tr = st["mains"][ifo]
    rate = np.interp(tb, tr.t, np.abs(tr.dfreq_rate)); dfr = np.interp(tb, tr.t, tr.dfreq)
    pstd = np.interp(tb, tr.t, tr.phi_std)
    nis = np.interp(tb, tr.t[: len(tr.nis)], tr.nis) if np.ndim(tr.nis) == 1 else np.interp(tb, tr.t[: tr.nis.shape[-1]], np.atleast_2d(tr.nis).mean(0))
    o = np.argsort(blk[gb])[::-1][:8]
    print(ifo, f0, "top blocks (t, excess):", [(int(tb[gb][i]), round(blk[gb][i], 2)) for i in o])
    for name, v in (("|dfreq_rate|", rate), ("dfreq", dfr), ("phi_std", pstd), ("nis", nis)):
        r, p = spearmanr(blk[gb], v[gb])
        print("   spearman vs", name, round(r, 3), f"p={p:.1e}")
