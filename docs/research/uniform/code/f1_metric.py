"""Figure 1: the uniformity metric per band for raw / standard / residual vs the Gaussian null."""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *

res = np.load(SCR + "cache/s1_metric.npy", allow_pickle=True).item()
OUT = "/Users/thijs/Projects/overtone/docs/research/uniform/"
variants = ["raw", "standard", "residual"]
metrics = [("fexcess_Hz", 64.0, "hour-mean excess [Hz-equiv.]\n(64 s x 1/64 Hz cells)", True),
           ("frac>10/exp", 64.0, "cells with z > 10, / Gaussian expectation\n(64 s cells)", True),
           ("Bvar", 4.0, "band-power variance, / null\n(4 s columns)", True)]


def shade(c, w):
    c = np.array(to_rgb(c)); return tuple(1 - w * (1 - c))


fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
xb = np.arange(len(BANDS))
for r, ifo in enumerate(("H1", "L1")):
    for c, (key, sec, lab, log) in enumerate(metrics):
        ax = axes[r, c]
        nulls = np.array([[res[(ifo, f"null{s}", sec, b)][key] for b in BANDS] for s in range(3)])
        for i, v in enumerate(variants):
            vals = np.array([res[(ifo, v, sec, b)][key] for b in BANDS])
            if key == "Bvar":
                vals = vals / nulls.mean(0)
            ax.bar(xb + (i - 1) * 0.27, np.maximum(vals, 1e-3), 0.27, color=shade(COL[ifo], (0.3, 0.6, 1.0)[i]),
                   edgecolor="k" if v == "residual" else "none", lw=0.5, label=v)
        if key == "fexcess_Hz":
            ax.plot(xb, np.maximum(np.abs(nulls).max(0), 1e-3), "k_", ms=18, mew=1.5, label="|null| max (3 sims)")
        elif key == "frac>10/exp":
            ax.axhline(1, color="k", lw=0.8, ls="--", label="null = 1")
        else:
            ax.axhline(1, color="k", lw=0.8, ls="--", label="null = 1")
        ax.set_yscale("log")
        ax.set_xticks(xb, [f"{a}-{b}" for a, b in BANDS])
        if r == 0:
            ax.set_title(lab, fontsize=9)
        if c == 0:
            ax.set_ylabel(ifo, color=COL[ifo], fontsize=12)
        ax.grid(alpha=0.25, axis="y")
        if r == 0 and c == 0:
            ax.legend(fontsize=7, frameon=False)
for ax in axes[1]:
    ax.set_xlabel("band [Hz]")
fig.suptitle("Uniformity metric: spectrogram cells / smooth time-independent PSD should be iid Exp(1)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT + "fig1_metric.png", dpi=110)
