"""Figure 2: leftover p-values (network rho^2, H1 |z|, L1 |z|) over 100 LVK posterior draws, with our template's
and the LVK max-L residual's values marked."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = "/private/tmp/claude-501/s/888114121113/scratchpad/lvktemplate"
EV = ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521"]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
rng = np.random.default_rng(0)
for a, (key, okey, title) in zip(axs, (("p", "leftover_p", "network ρ²"), ("p_H1", "leftover_p_H1", "H1 |z|"),
                                       ("p_L1", "leftover_p_L1", "L1 |z|"))):
    for y, ev in enumerate(EV):
        rows = json.load(open(f"{D}/{ev}_posterior.json"))["rows"]
        cmp = json.load(open(f"{D}/{ev}_compare.json"))
        ps = np.array([r[key] for r in rows[1:]])
        a.scatter(ps, y + rng.uniform(-0.18, 0.18, len(ps)), s=10, color="#9c9c9c", alpha=0.6, lw=0,
                  label="LVK posterior draws" if y == 0 else None)
        a.scatter([cmp["leftover_lvk"][okey]], [y], s=70, marker="D", color="#f47230", edgecolor="white", lw=1.5,
                  zorder=3, label="LVK max-L" if y == 0 else None)
        a.scatter([cmp["leftover_ours"][okey]], [y], s=70, marker="o", color="#257de0", edgecolor="white", lw=1.5,
                  zorder=3, label="our template" if y == 0 else None)
    a.set_xscale("log")
    a.set_xlim(1e-3, 1.05)
    a.axvline(0.05, color="#666666", lw=0.8, ls=":")
    a.set_title(f"leftover p, {title}", fontsize=10)
    a.set_xlabel("p (off-source null; small = signal left)")
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.2, axis="x")
axs[0].set_yticks(range(len(EV)), EV)
axs[0].invert_yaxis()
axs[0].legend(fontsize=7, loc="lower left", frameon=False)
fig.tight_layout()
fig.savefig("/Users/thijs/Projects/overtone/docs/research/lvktemplate/posterior_leftover.png", dpi=90)
