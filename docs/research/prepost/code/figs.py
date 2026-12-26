"""Figures of the prepost report from docs/research/prepost/results.{json,npz}.
uv run python docs/research/prepost/code/figs.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parents[1]
R = json.loads((OUT / "results.json").read_text())
A = np.load(OUT / "results.npz")
SC = np.array(R["scales"])
BANDS = R["bands"]
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})
DIV = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#257de0", "#efefef", "#ec4647", "#a51f20"])

# 1. z maps of the all-event stacks
fams = [("L", "power log ratio post/pre"), ("LxL", "coincident H1×L1 product"), ("K", "excess kurtosis post − pre"),
        ("S", "level of pre+post vs whole span")]
fig, ax = plt.subplots(1, 5, figsize=(11, 3.1), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.16]})
for a, (k, title) in zip(ax[:4], fams):
    z = A[f"all_{k}_z"]
    im = a.imshow(z.T, origin="lower", cmap=DIV, vmin=-4, vmax=4, aspect="auto")
    g = R["groups"]["all"][k]
    a.set_title(f"{title}\nmax|z| {g['zmax_abs']:.2f}, global p {g['p_global']:.2f}", fontsize=8, color=TXT)
    a.set_xticks(range(len(SC)), [f"{s:g}" for s in SC])
    a.set_yticks(range(len(BANDS)), BANDS if a is ax[0] else [])
    a.set_xlabel("window T (s)")
    for s in range(z.shape[0]):
        for b in range(z.shape[1]):
            if abs(z[s, b]) >= 2:
                a.text(s, b, f"{z[s, b]:.1f}", ha="center", va="center", fontsize=6.5, color=TXT)
ax[0].set_ylabel("band (Hz)")
gz = A["all_G_z"]
im2 = ax[4].imshow(gz[:, None], origin="lower", cmap=DIV, vmin=-4, vmax=4, aspect="auto")
ax[4].set_yticks(range(len(SC)), [f"{s:g}" for s in SC])
ax[4].set_xticks([])
ax[4].yaxis.tick_right()
ax[4].set_title(f"flag rate\np {R['groups']['all']['G']['p_global']:.2f}", fontsize=8)
for s, v in enumerate(gz):
    ax[4].text(0, s, f"{v:.1f}", ha="center", va="center", fontsize=6.5)
cb = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.05)
cb.set_label("z vs fake-merger null")
fig.suptitle("Post- vs pre-merger residual, 39 events, 78 detector-events: z per cell (|z| ≥ 2 labelled)",
             fontsize=9, color=TXT, x=0.45, y=1.06)
fig.savefig(OUT / "zmaps.png", dpi=110, bbox_inches="tight")
plt.close(fig)

# 2. stack mean power log ratio vs T, per band, with the null 95 % band
null = A["all_L_null"].astype(float)
on = A["all_L_on"]
fig, ax = plt.subplots(3, 3, figsize=(9, 6.2), sharex=True)
for b, a in enumerate(ax.flat):
    lo, hi = np.nanquantile(null[:, :, b], [0.025, 0.975], axis=0)
    lo3, hi3 = np.nanquantile(null[:, :, b], [0.0015, 0.9985], axis=0)
    a.fill_between(SC, 100 * lo3, 100 * hi3, color="#dcdcdc", lw=0, label="null 99.7 %")
    a.fill_between(SC, 100 * lo, 100 * hi, color="#b5b5b5", lw=0, label="null 95 %")
    a.plot(SC, 100 * on[:, b], color="#257de0", lw=2, marker="o", ms=4, label="merger")
    a.axhline(0, color=TXT2, lw=0.6)
    a.set_xscale("log")
    a.set_title(f"{BANDS[b]} Hz" if b else "full band", fontsize=8, color=TXT)
    if b % 3 == 0:
        a.set_ylabel("mean log(P_post/P_pre) (%)")
for a in ax[-1]:
    a.set_xticks(SC, [f"{s:g}" for s in SC])
    a.set_xlabel("window T (s)")
ax[0, 0].legend(frameon=False, fontsize=7, loc="upper right")
fig.suptitle("Stacked post/pre power ratio at the merger against 20 000 fake-merger stacks", fontsize=9, color=TXT)
fig.tight_layout()
fig.savefig(OUT / "ratio_vs_scale.png", dpi=100)
plt.close(fig)

# 3. sensitivity
rows = R["sensitivity"]["rows"]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
seq = plt.get_cmap("Blues")(np.linspace(0.35, 1.0, 8))
for a, key, title in ((ax[0], "x50", "detected (global p < 0.01) in 50 % of null realisations"),
                      (ax[1], "x90", "in 90 %")):
    for b in range(1, 9):
        r = [q for q in rows if q["kind"] == f"band{b}"]
        a.plot([q["T_inj"] for q in r], [100 * q[key] for q in r], color=seq[b - 1], lw=1.6, marker="o", ms=3)
        if b <= 4:
            a.text(r[-1]["T_inj"] * 1.12, 100 * r[-1][key], BANDS[b], fontsize=6.5, va="center", color=TXT2)
        elif b == 8:
            a.text(r[-1]["T_inj"] * 1.12, 100 * r[-1][key] * 0.85, "200-2000\n(4 bands)", fontsize=6.5,
                   va="top", color=TXT2)
    r = [q for q in rows if q["kind"] == "broadband"]
    a.plot([q["T_inj"] for q in r], [100 * q[key] for q in r], color="#f47230", lw=2.2, marker="s", ms=4,
           label="broadband (all bands)")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xticks(SC, [f"{s:g}" for s in SC])
    a.set_xlim(0.8, 1100)
    a.set_xlabel("injection length T_inj after the protected window (s)")
    a.set_title(title, fontsize=8, color=TXT)
    a.grid(True, which="major", color="#e6e6e6", lw=0.6)
ax[0].set_ylabel("smallest excess power x (% of local band power)")
ax[0].legend(frameon=False, fontsize=7, loc="upper right")
fig.suptitle("Sensitivity: post-merger power excess added to every detector-event (blue: one band, label at right)",
             fontsize=9, color=TXT)
fig.tight_layout()
fig.savefig(OUT / "sensitivity.png", dpi=100)
plt.close(fig)
for p in ("zmaps.png", "ratio_vs_scale.png", "sensitivity.png"):
    print(p, (OUT / p).stat().st_size // 1024, "kB")
