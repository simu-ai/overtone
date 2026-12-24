"""Figure 1: whitened (20-400 Hz) residuals at the merger, ours vs LVK max-L, and the difference ours - LVK."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = "/private/tmp/claude-501/s/888114121113/scratchpad/lvktemplate"
EV = ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521"]
fig, ax = plt.subplots(5, 2, figsize=(10, 10), sharex=True)
for r, ev in enumerate(EV):
    z = np.load(f"{D}/{ev}_traces.npz")
    for c, ifo in enumerate(["H1", "L1"]):
        a = ax[r, c]
        t = z[f"{ifo}_t"]
        for off, key, col, lab in ((3.0, "clean", "#9c9c9c", "cleaned data"), (0.0, "ours", "#257de0", "residual, our template"),
                                   (-3.0, "lvk", "#f47230", "residual, LVK max-L"), (-6.0, "diff", "#191919", "ours − LVK")):
            a.plot(t, z[f"{ifo}_{key}"] + off, color=col, lw=0.9, label=lab)
        a.set_xlim(-0.35, 0.1)
        a.set_ylim(-8, 5.5); a.set_yticks([3, 0, -3, -6], ['data', 'ours', 'LVK', 'diff'], fontsize=7)
        a.text(0.02, 0.88, f"{ev} {ifo}", transform=a.transAxes, fontsize=9, color="#191919")
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
for a in ax[-1]:
    a.set_xlabel("t − fitted merger [s]")
for a in ax[:, 0]:
    a.set_ylabel("whitened [σ]; lanes 3σ apart", fontsize=8)

fig.suptitle("Whitened residual at the merger (20–400 Hz): our template vs LVK GWTC-2.1 XPHM max-L", fontsize=10)
fig.tight_layout()
fig.savefig("/Users/thijs/Projects/overtone/docs/research/lvktemplate/traces.png", dpi=80)
