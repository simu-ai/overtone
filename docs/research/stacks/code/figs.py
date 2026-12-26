"""Figures of the stacks report from results_{noviolin,full}.{json,npz}.

uv run python docs/research/stacks/code/figs.py"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import lib

OUT = HERE.parent
# STACKS_OUT: results directory (default docs/research/stacks; the line-gap re-run writes stacks/v1)
OUT = Path(os.environ.get("STACKS_OUT", OUT))
# STACKS_MAIN: the main variant (default noviolin; the line-gap re-run: full); ALT the other
MAIN = os.environ.get("STACKS_MAIN", "noviolin")
ALT = "full" if MAIN == "noviolin" else "noviolin"
ALT_LABEL = "violin row kept" if ALT == "full" else "violin row dropped"
R = {v: json.loads((OUT / f"results_{v}.json").read_text()) for v in ("noviolin", "full")}
Z = {v: np.load(OUT / f"results_{v}.npz") for v in ("noviolin", "full")}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE = "#2a6fb0", "#d0702a"


def tf(ax, A, T, F, cmap, vmin, vmax, title, tlab, flab, flog=True):
    m = ax.pcolormesh(np.arange(len(T)), np.arange(len(F)), A.T, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
    ti = [k for k, t in enumerate(T) if t in (-2, -1, -0.5, -0.25, -0.125, -0.04, 0.04, 0.125, 0.25, 0.5, 1,
                                                -2000, -500, -200, -100, -50, -25, 25, 50, 100, 200, 500, 1000)]
    ax.set_xticks(ti, [f"{T[k]:g}" for k in ti], rotation=60)
    fi = range(0, len(F), 2)
    ax.set_yticks(list(fi), [f"{F[k]:.0f}" if F[k] > 5 else f"{F[k]:g}" for k in fi])
    k0 = np.searchsorted(T, 0)
    ax.axvline(k0 - 0.5 if T[k0] != 0 else k0, color="k", lw=0.6, ls=":")
    ax.set_xlabel(tlab), ax.set_ylabel(flab), ax.set_title(title, fontsize=8)
    plt.colorbar(m, ax=ax, fraction=0.05, pad=0.02)


# 1. the two stacks
z = Z[MAIN]
fig, ax = plt.subplots(2, 2, figsize=(10, 6.4))
for r, (g, T, F, tl, fl) in enumerate((("1", lib.T1, lib.F1, "t − merger [s] (bin edges)", "f [Hz]"),
                                       ("2", lib.T2, lib.F2, "t / M_total (bin edges)", "f / f_220"))):
    k = f"s{g}_all"
    rr = R[MAIN]["stacks"][k]
    tf(ax[r, 0], z[f"{k}_on"] - 1, T, F, "RdBu_r", -0.3, 0.3,
       f"stack {g}: on-source mean power − 1 ({R[MAIN]['n_det']} detector-events)", tl, fl)
    tf(ax[r, 1], z[f"{k}_z"], T, F, "RdBu_r", -5, 5,
       f"stack {g}: z vs 5000 off-source stacks; max z {rr['zmax']:.1f}, global p {rr['p_global']:.2f}", tl, fl)
fig.tight_layout()
fig.savefig(OUT / "stacks.png", dpi=95)

# 2. nulls of the max-cell statistic + group p values
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for g, c in (("1", BLUE), ("2", ORANGE)):
    nu = z[f"s{g}_all_zmaxnull"]
    ax[0].hist(nu, bins=60, range=(1.5, 9), histtype="step", color=c, lw=1.2, density=True,
               label=f"stack {g}: null max z")
    ax[0].axvline(R[MAIN]["stacks"][f"s{g}_all"]["zmax"], color=c, lw=1.5, label=f"stack {g} on-source")
ax[0].axvline(R[ALT]["stacks"]["s1_all"]["zmax"], color=BLUE, lw=1.2, ls="--",
              label=f"stack 1, {ALT_LABEL}")
ax[0].set_xlabel("max over cells of z"), ax[0].set_ylabel("density"), ax[0].legend(fontsize=7, frameon=False)
ax[0].set_title("look-elsewhere: max-cell statistic", fontsize=8)
names = ["all", "heavy", "light", "chi_high", "chi_low", "O1O2", "O3", "heavy-light", "chi_high-chi_low", "O1O2-O3"]
y = np.arange(len(names))
for g, c, dy in (("1", BLUE, -0.15), ("2", ORANGE, 0.15)):
    p = [R[MAIN]["stacks"][f"s{g}_{n}"]["p_global"] for n in names]
    ax[1].scatter(p, y + dy, color=c, s=22, label=f"stack {g}", zorder=3)
    pf = [R[ALT]["stacks"][f"s{g}_{n}"]["p_global"] for n in names]
    ax[1].scatter(pf, y + dy, facecolor="none", edgecolor=c, s=22, lw=0.8, zorder=2,
                  label=f"stack {g}, {ALT_LABEL}")
ax[1].set_xscale("log"), ax[1].set_xlim(1e-3, 1.2)
ax[1].axvline(0.05, color="0.5", lw=0.6, ls=":"), ax[1].axvline(0.05 / 20, color="0.5", lw=0.6, ls="--")
ax[1].text(0.05 / 20, len(names) - 0.4, "0.05/20", fontsize=6, color="0.4")
ax[1].set_yticks(y, [n.replace("chi", "χ_eff") for n in names]), ax[1].invert_yaxis()
ax[1].set_xlabel("global p (max-cell excess; |z| for differences)"), ax[1].legend(fontsize=7, frameon=False)
ax[1].set_title("groups (split at the median M_total / χ_eff)", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "nulls.png", dpi=95)

# 3. sensitivity (injections at the merger) + the fit deficit
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for (kind, ls) in (("ringdown", "-"), ("burst", "--")):
    for g, c in (("1", BLUE), ("2", ORANGE)):
        rows = R[MAIN]["injections"][f"{kind}_s{g}"]
        ax[0].plot([r["rho"] for r in rows], [r["p_global"] for r in rows], ls, color=c, marker="o", ms=4,
                   lw=1.5, label=f"{kind} → stack {g}")
ax[0].set_yscale("log"), ax[0].axhline(1 / 5001, color="0.6", lw=0.6, ls=":")
ax[0].set_xlabel(f"injected whitened SNR per detector (all {R[MAIN]['n_det']})"), ax[0].set_ylabel("global p")
ax[0].legend(fontsize=7, frameon=False), ax[0].set_title(
    "sanity injections into the real residuals at the merger\nringdown: f_220, τ_220 of each event; burst: 250 Hz, Q 8, +20 ms",
    fontsize=8)
lab, on, ex = [], [], []
for g in ("1", "2"):
    tw = R[MAIN][f"tplweighted{g}"]
    ax[1].errorbar([int(g) - 1], [tw["on"] - tw["null_mean"]], yerr=[tw["null_sd"]], fmt="o", color="k",
                   label="on-source − null (±1σ null)" if g == "1" else None)
    for m, c in (("m1", "#9ab"), ("m8", "#579"), ("m15", "#235")):
        ax[1].scatter([int(g) - 1 + 0.15], [tw[f"expected_shift_{m}"]], marker="_", s=200, color=c,
                      label=f"expected, {m[1:]} fitted directions" if g == "1" else None)
ax[1].axhline(0, color="0.6", lw=0.6)
ax[1].set_xticks([0, 1], ["stack 1", "stack 2"]), ax[1].set_xlim(-0.5, 1.6)
ax[1].set_ylabel("template-weighted mean power − null"), ax[1].legend(fontsize=7, frameon=False)
ax[1].set_title("residual power along the template's track: the fit deficit", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "sensitivity.png", dpi=95)
