"""Figures: normalisation.png (off-source check), zmaps.png / zmaps_rank.png (per-cell z, post and mirror; the
rank-based variant), sensitivity.png.

uv run python docs/research/wavelet/code/figs.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import inject  # noqa: E402
import lib  # noqa: E402

OUT = HERE.parent
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
LEVC = plt.cm.viridis(np.linspace(0.05, 0.85, len(lib.LEVELS)))


def normalisation():
    d = np.load(OUT / "describe.npz")
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9), constrained_layout=True)
    for c, j in zip(LEVC, lib.LEVELS):
        sl = lib.LEVEL_SL[j]
        f = lib.NODE_FC[sl]
        lab = f"L{j} ({2048 / 2 ** j:g} Hz)"
        ax[0].plot(f, d["rms_med"][sl], color=c, lw=1, label=lab)
        ax[1].plot(f, d["kurt_med"][sl], color=c, lw=1)
        ax[2].plot(f, d["tails_mean"][sl, 1] / 6.334e-5, color=c, lw=1)
    ax[0].set_ylabel("off-source rms (median over 226)")
    ax[1].set_ylabel("excess kurtosis (median)")
    ax[2].set_ylabel("|c| > 4 rms: mean fraction / Gaussian")
    ax[2].set_yscale("log")
    ax[0].legend(frameon=False, fontsize=6.5)
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("node centre frequency (Hz)")
    ax[1].axhline(0, color="0.6", lw=0.6)
    ax[2].axhline(1, color="0.6", lw=0.6)
    fig.suptitle("Off-source wavelet-packet coefficients (sym8) of the whitened residual: normalisation check",
                 fontsize=9)
    fig.savefig(OUT / "normalisation.png", dpi=110)


def zmaps(src="results.npz", dst="zmaps.png", what="pre-registered, mean/sd z"):
    R = np.load(OUT / src)
    fams = ["V", "K", "T4", "AD"]
    fig, ax = plt.subplots(1, 4, figsize=(10, 4.4), constrained_layout=True, sharey=True)
    for a, f in zip(ax, fams):
        z = R[f"{f}_z"].T                       # (NB, NW)
        im = a.imshow(z, aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4, interpolation="nearest")
        a.axvline(4.5, color="k", lw=0.6)
        a.axvline(9.5, color="k", lw=1.2)
        a.set_xticks(range(lib.NW))
        a.set_xticklabels([f"{T:g}" for T in lib.TS] * 3, fontsize=6)
        a.set_title({"V": "V variance ratio", "K": "K kurtosis diff.", "T4": "T4 tail >4σ", "AD": "AD signed"}[f])
        for k in range(1, lib.NB):
            if lib.BANDS[k][0] != lib.BANDS[k - 1][0]:
                a.axhline(k - 0.5, color="0.3", lw=0.4)
    ax[0].set_yticks(range(lib.NB))
    ax[0].set_yticklabels(lib.BAND_LABEL, fontsize=5.5)
    fig.colorbar(im, ax=ax, shrink=0.6, label="z vs 10 000 fake-time stacks")
    fig.supxlabel("T (s) in each panel: post [0, T)  |  post [50 ms, T)  |  mirror [p0 - T, p0)", fontsize=8)
    fig.suptitle("Stacked post / pre-reference statistics, 113 events, 226 detector-events (positive = excess); "
                 f"fixed null, {what}", fontsize=9)
    fig.savefig(OUT / dst, dpi=100)


def zmaps_rank():
    zmaps("results_rank.npz", "zmaps_rank.png", "rank-based variant (secondary)")


def sensitivity():
    S = json.loads((OUT / "sensitivity.json").read_text())["detail"]
    SR = json.loads((OUT / "sensitivity_rank.json").read_text())["detail"]
    fams = ["Vn", "V", "K", "T4", "AD", "C"]
    cols = dict(zip(fams, ["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#dd8452", "#937860"]))
    xl = {"ringdown": "ε (× own ringdown SNR per detector)", "burst": "burst SNR per detector",
          "impulses": "impulse energy fraction f in [0, 1 s) (fixed power)"}
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True, sharey=True)
    for a, typ in zip(ax, inject.TYPES):
        amps = inject.AMPS[typ]
        for f in fams:
            fr = [S[typ][str(x)][f]["frac_fake"] for x in amps]
            a.plot(amps, fr, "o-", ms=3, lw=1, color=cols[f], label=f)
            a.plot(amps, [x[1] for x in SR[typ][f]], "s--", ms=2.5, lw=0.8, color=cols[f], alpha=0.7)
        a.set_xscale("log")
        a.set_xticks(amps)
        a.set_xticklabels([f"{x:g}" for x in amps], fontsize=6.5)
        a.minorticks_off()
        a.set_xlabel(xl[typ])
        a.set_title(typ)
        a.axhline(0.5, color="0.7", lw=0.5, ls=":")
        a.axhline(0.9, color="0.7", lw=0.5, ls=":")
    ax[0].set_ylabel("detected (p < 0.01), 20 fake-time sets")
    ax[0].legend(frameon=False, fontsize=6.5)
    fig.suptitle("Fixed null: solid = pre-registered (mean/sd z), dashed = rank-based variant (secondary)", fontsize=8)
    fig.savefig(OUT / "sensitivity.png", dpi=110)


if __name__ == "__main__":
    which = sys.argv[1:] or ["normalisation", "zmaps", "zmaps_rank", "sensitivity"]
    for w in which:
        globals()[w]()
