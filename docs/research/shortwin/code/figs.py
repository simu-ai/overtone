"""Figures of the shortwin study: maps.png (z of the four excess-power maps), echo.png (echo delay and comb z),
sensitivity.png (detection fraction vs injected amplitude).

uv run python docs/research/shortwin/code/figs.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import lib  # noqa: E402

OUT = HERE.parent
INK, INK2 = "#191919", "#666666"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
DIV = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#84b9f3", "#efefef", "#f9b08a", "#b8430f"])
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def zvec(R, fam, key):
    s = (lib.TF_SL if fam == "tf" else lib.ECHO_SL)[key]
    z = (R[f"on_{fam}"][s] - R[f"mu_{fam}"][s]) / R[f"sd_{fam}"][s]
    z[~R[f"cols_{fam}"][s]] = np.nan
    return z


def maps(R, res):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    spec = [("post_sc", "T1M", lib.TS_SC, lib.FS_SC, "t / M after merger", "f / f220"),
            ("pre_sc", "T3M", lib.TS_SC, lib.FS_SC, "t / M before merger (mirror)", "f / f220"),
            ("post_ab", "T1S", lib.TS_AB * 1e3, lib.FS_AB, "ms after merger", "Hz"),
            ("pre_ab", "T3S", lib.TS_AB * 1e3, lib.FS_AB, "ms before merger (mirror)", "Hz")]
    for ax, (key, t, te, fe, xl, yl) in zip(axs.T.ravel(), spec):
        z = zvec(R, "tf", key).reshape(len(fe) - 1, len(te) - 1)
        im = ax.imshow(z, origin="lower", aspect="auto", cmap=DIV, vmin=-4, vmax=4, interpolation="nearest")
        ax.set_facecolor("#ffffff")
        xt = np.arange(len(te))[::2]
        ax.set_xticks(xt - 0.5, [f"{v:.3g}" for v in te[::2]], rotation=45)
        yt = np.arange(len(fe))[::2]
        ax.set_yticks(yt - 0.5, [f"{v:.3g}" for v in fe[::2]])
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        r = res["tests"][t]
        ax.set_title(f"{t}: max z {r['max_z']:.2f}, p {r['p']:.2f}; min z {r['min_z']:.1f}", color=INK, fontsize=8)
    fig.colorbar(im, ax=axs, shrink=0.6, label="z (on-source vs fake-merger null); blank = not tested")
    fig.savefig(OUT / "maps.png", dpi=110)


def echo(R, res):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), constrained_layout=True)
    fig.suptitle("x axis log: the delay-0 point is left off", color=INK2, fontsize=7)
    spec = [("echo_M", "T2M", lib.D_M, "delay / M"), ("echo_S", "T2S", lib.D_S * 1e3, "delay (ms)"),
            ("comb_M", "T2cM", lib.C_M, "comb spacing / M"), ("comb_S", "T2cS", lib.C_S * 1e3, "comb spacing (ms)")]
    for ax, (key, t, x, xl) in zip(axs.ravel(), spec):
        z = zvec(R, "echo", key)
        ax.plot(x, z, color=BLUE, lw=0.8, label="post-merger")
        if key == "echo_M":
            ax.plot(x, zvec(R, "echo", "echo_pre_M"), color=ORANGE, lw=0.6, alpha=0.8, label="pre-merger mirror")
            ax.legend(frameon=False, loc="upper left")
        q = res["tests"][t]["null_max_z_q99"]
        ax.axhline(q, color=INK2, lw=0.8, ls="--")
        ax.text(x[np.isfinite(z)][-1], q, "null max-z, 99 %", ha="right", va="bottom", color=INK2, fontsize=7)
        ax.axhline(0, color="#cccccc", lw=0.6)
        ax.set_xlabel(xl)
        ax.set_ylabel("z")
        ax.set_xscale("log")
        ax.set_xlim(x[x > 0][0], x[np.isfinite(z)][-1])
        r = res["tests"][t]
        ax.set_title(f"{t}: max z {r['max_z']:.2f}, p {r['p']:.2f}", color=INK, fontsize=8)
    fig.savefig(OUT / "echo.png", dpi=110)


def sensitivity():
    S = json.loads((OUT / "sensitivity.json").read_text())
    eps = np.array(S["eps"])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True, sharey=True)
    show = {"ringdown": ("T2M", "T2S", "T1M", "T1S"), "echo300M": ("T2cM", "T2M", "T1M"),
            "echo0.1s": ("T2cS", "T2S", "T1S")}
    cols = [BLUE, ORANGE, AQUA, YELLOW]
    for ax, ty in zip(axs, S["types"]):
        for c, t in zip(cols, show[ty]):
            d = S["by_type"][ty][t]
            ax.plot(eps[1:], d["frac_detected"][1:], color=c, lw=2, marker="o", ms=4, label=t)
            if d["on_source_eps"] is not None:
                ax.plot([d["on_source_eps"]], [1.04], marker="v", color=c, ms=6, ls="none")
        ax.set_xscale("log")
        ax.set_xlabel("eps")
        ax.set_title({"ringdown": "extra ringdown at merger", "echo300M": "echo train, 300 M spacing",
                      "echo0.1s": "echo train, 0.1 s spacing"}[ty], color=INK, fontsize=8)
        ax.legend(frameon=False, fontsize=7, loc="center right")
        ax.axhline(0.5, color="#cccccc", lw=0.6)
        ax.axhline(0.9, color="#cccccc", lw=0.6)
    axs[0].set_ylabel("fraction detected (p < 0.01)\n30 fake-time sets; triangle = on-source")
    fig.supxlabel("eps = injected SNR / the event's ringdown SNR, per detector", color=INK, fontsize=8)
    fig.savefig(OUT / "sensitivity.png", dpi=110)


if __name__ == "__main__":
    R = np.load(OUT / "results.npz")
    res = json.loads((OUT / "results.json").read_text())
    maps(R, res)
    echo(R, res)
    if (OUT / "sensitivity.json").exists():
        sensitivity()
