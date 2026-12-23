"""Figure 4: round-1 metric before / after, per detector and band (64 s x 1/64 Hz cells): hour-mean excess
(Hz-eq), number of significant hour-mean bins (stripes, p < 1e-6), and z > 10 cells relative to expectation."""
import pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from r2common import *

ev = pickle.load(open(SCR + "cache/eval.pkl", "rb"))
bands = ((15, 60), (60, 300), (300, 1000), (1000, 2000))
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (key, lab) in zip(axes, (("exc", "hour-mean excess [Hz-eq] (bars floored at 0.3)"), ("sig", "significant 64 s bins (stripes)"),
                                 ("z10", "z > 10 cells / expected"))):
    w = 0.2
    for j, (ifo, v) in enumerate([(i, v) for i in ("H1", "L1") for v in ("before", "best")]):
        vals = [max(ev[ifo][v][f"{key}_{lo}_{hi}"], 0.3) for lo, hi in bands]  # bars floored at 0.3 (H1 1000-2000 Hz after: -0.01)
        ax.bar(np.arange(4) + (j - 1.5) * w, vals, w, color=COL[ifo], alpha=0.4 if v == "before" else 1.0,
               label=f"{ifo} {'before' if v == 'before' else 'after resonance'}")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{lo}-{hi} Hz" for lo, hi in bands], fontsize=8)
    ax.set_yscale("log"); ax.set_title(lab, fontsize=9)
    if key == "z10":
        ax.axhline(1, color="0.5", lw=0.8)
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT + "fig4_metric.png", dpi=90)
