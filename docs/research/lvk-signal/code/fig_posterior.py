"""Figure: leftover p of the 100 posterior draws per event (network, H1, L1) and the run's max-L value.
Usage: fig_posterior.py OUT.png"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from overtone.data import DATA_DIR

EVENTS = ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521"]
R = DATA_DIR / "runs"
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, key, label in zip(axes, ("p", "p_H1", "p_L1"), ("network", "H1", "L1")):
    for k, e in enumerate(EVENTS):
        z = np.load(R / f"{e}-lvk_leftover_posterior.npz")
        s = json.loads((R / f"{e}-lvk_summary.json").read_text())
        y = k + np.random.default_rng(k).uniform(-0.25, 0.25, len(z[key]))
        ax.scatter(z[key], y, s=7, color="0.45", alpha=0.6, lw=0, label="posterior draws" if k == 0 else None)
        run_p = s["leftover_p" if key == "p" else f"leftover_{key}"]
        ax.plot([run_p], [k], "D", color="#d6604d", ms=6, label="max-L (run)" if k == 0 else None)
    ax.axvline(0.05, color="k", lw=0.6, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(5e-4, 1.05)
    ax.set_title(f"leftover p, {label}")
    ax.set_xlabel("p")
axes[0].set_yticks(range(len(EVENTS)), EVENTS)
axes[0].legend(loc="lower left", fontsize=8)
plt.tight_layout()
plt.savefig(sys.argv[1], dpi=110)
