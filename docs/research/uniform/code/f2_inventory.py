"""Figure 2: hour-mean normalised spectrum (64 s x 1/64 Hz), 15-400 Hz, raw vs residual, structures classified."""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as ss
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *

OUT = "/Users/thijs/Projects/overtone/docs/research/uniform/"
inv = pd.read_csv(SCR + "cache/inventory_64s.csv")
MK = {"a": ("v", "(a) residue at a modelled line"), "b": ("o", "(b) unmodelled narrow line"),
      "c": ("s", "(c) broad feature"), "b-violin": ("^", "(b) violin / BS-violin band"), "e": ("x", "(e) transient-dominated")}
fig, axes = plt.subplots(2, 1, figsize=(13, 6.6), sharex=True)
thr = ss.gamma.isf(1e-6, 59, scale=1 / 59)
for ax, ifo in zip(axes, ("H1", "L1")):
    for what, alpha, lw in (("raw", 0.6, 0.6), ("res", 1.0, 0.6)):
        f, t, Z = normalised(load(ifo, what), 64.0)
        k = (f >= 15) & (f <= 400)
        m = Z[:, k].mean(0)
        ax.semilogy(f[k], np.maximum(m, 0.3), color=COL[ifo] if what == "res" else "0.6", lw=lw, alpha=alpha,
                    label="residual" if what == "res" else "raw")
    ax.axhline(thr, color="k", lw=0.7, ls="--", label=f"significance (p=1e-6/bin): {thr:.2f}")
    d = inv[(inv.ifo == ifo) & (inv.f_peak <= 400)]
    for cls, (mk, lab) in MK.items():
        e = d[d.cls == cls]
        if len(e):
            ax.plot(e.f_peak, e.peak * 1.6, mk, ms=5, mfc="none", mec="k", mew=0.8, ls="none", label=lab)
    ax.set_ylim(0.5, 3e4)
    ax.set_ylabel(f"{ifo}  hour-mean power / smooth PSD")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper right")
axes[1].set_xlabel("frequency [Hz]")
axes[1].set_xlim(15, 400)
fig.suptitle("What is left: hour-mean of the normalised 64 s spectrogram (1 = uniform). Markers: classified structures", fontsize=10)
fig.tight_layout()
fig.savefig(OUT + "fig2_inventory.png", dpi=100)
