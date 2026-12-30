"""Figures: calib.png (on-source min z and count of z < -3 cells against the null, pre-registered and rank-based),
explain.png (A vs B). Post-hoc.

uv run python docs/research/deficit/code/figs.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "wavelet" / "code"))
sys.path.insert(0, str(HERE))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = HERE.parent
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
TESTS = ["AD_post", "AD_mirror", "C_post", "V_post", "V_mirror"]


def calib():
    C = json.loads((OUT / "calib.json").read_text())
    A = np.load(OUT / "calib.npz")
    fig, ax = plt.subplots(2, len(TESTS) + 1, figsize=(12, 4.6), constrained_layout=True)
    for r, tag in enumerate(("prereg", "rank")):
        for c, t in enumerate(TESTS):
            a = ax[r, c]
            nm = A[f"{tag}_{t}_nullmin"]
            v = C[tag]["tests"][t]
            a.hist(nm[np.isfinite(nm)], 60, color="0.65")
            a.axvline(v["min_z"], color="#c44e52", lw=1.5)
            a.set_title(f"{t}: min z {v['min_z']:.2f}, p {v['p_min']:.3f}", fontsize=7.5)
            if c == 0:
                a.set_ylabel(f"{'pre-registered (mean/sd)' if tag == 'prereg' else 'rank-based'}\nnull stacks")
            if r == 1:
                a.set_xlabel("per-stack min z over cells")
        a = ax[r, -1]
        g = C[tag]["global"]
        lab = ["min z\npost", "min z\nmirr.", "min z\nall", "count\npost", "count\nmirr.", "count\nall"]
        ps = [g[k]["global_p"] for k in ("min_z_post", "min_z_mirror", "min_z_all", "count_post", "count_mirror",
                                          "count_all")]
        a.bar(range(6), ps, color="#4c72b0")
        a.set_xticks(range(6))
        a.set_xticklabels(lab, fontsize=6.5)
        a.axhline(0.05, color="0.5", ls=":", lw=0.8)
        a.set_ylim(0, 1)
        a.set_title("global deficit p", fontsize=7.5)
    fig.suptitle("Post-hoc two-sided calibration of the wavelet study's deficits: on-source (red) vs 10 000 null "
                 "stacks (same draws)", fontsize=9)
    fig.savefig(OUT / "calib.png", dpi=110)


def explain():
    import far
    E = json.loads((OUT / "explain.json").read_text())
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.3), constrained_layout=True)
    # (a) shape: survival z per |u'| edge
    a = ax[0]
    edges = E["B_shape"]["survival_edges"]
    for k, col in (("mirror all", "#4c72b0"), ("post0 all", "#c44e52"), ("mirror 32-64 Hz", "#55a868"),
                   ("post0 1024-2048 Hz", "#8172b2")):
        z = np.array(E["B_shape"]["cells"][k]["survival_z"], float)
        m = np.array(edges) <= 4.5                          # beyond, the replica MAD is ~0 (few counts)
        a.plot(np.array(edges)[m], z[m], "o-", ms=3, lw=1, color=col, label=k)
    a.axhline(0, color="0.6", lw=0.6)
    a.set_xlabel("|u'| threshold x")
    a.set_ylabel("z of stacked fraction |u'| > x (vs replicas)")
    a.set_title("(B) where in |u'| is the deficit?", fontsize=8)
    a.legend(frameon=False, fontsize=6)
    # (b) A: score vs template fraction bins
    a = ax[1]
    for st, col in (("V", "#4c72b0"), ("AD", "#dd8452")):
        ks = [k for k in E["A_score_vs_template"] if k.startswith(f"{st} all x")]
        z = [E["A_score_vs_template"][k]["z"] for k in ks]
        a.plot(range(len(ks)), z, "o-", color=col, label=st)
    a.set_xticks(range(len(ks)))
    a.set_xticklabels(["0", "1e-6", "1e-5", "1e-4", "1e-3", ">1e-2"], fontsize=6.5)
    a.set_xlabel("expected fit deficit per cell, m = 1 (template energy fraction / n)")
    a.set_ylabel("z of mean on-source rank score")
    a.axhline(0, color="0.6", lw=0.6)
    a.set_title("(A) deficit vs template in-band energy", fontsize=8)
    a.legend(frameon=False, fontsize=6.5)
    # (c) distance profile
    a = ax[2]
    if "B_distance" in E:
        z = [E["B_distance"][f"score V all | {l}"]["z"] for l in far.DLAB]
        z3 = [E["B_distance"][f"all | {l}"]["frac_gt3_over_gauss"]["z"] for l in far.DLAB]
        a.plot(range(len(z)), z, "o-", color="#4c72b0", label="V rank score")
        a.plot(range(len(z)), z3, "s--", color="#c44e52", label="stacked frac |u| > 3")
        a.set_xticks(range(len(z)))
        a.set_xticklabels(far.DLAB, rotation=60, ha="right", fontsize=6)
        a.axhline(0, color="0.6", lw=0.6)
        a.legend(frameon=False, fontsize=6.5)
    a.set_ylabel("z vs 150 fake replicas (all bands)")
    a.set_title("(B) vs distance from the merger (whole-span rms)", fontsize=8)
    # (d) SNR tertiles
    a = ax[3]
    for i, (wg, col) in enumerate((("post0", "#c44e52"), ("post50", "#dd8452"), ("mirror", "#4c72b0"))):
        z = [E["B_by_snr"][f"V {g} SNR {wg} all"]["z"] for g in ("low", "mid", "high")]
        a.plot(np.arange(3) + 0.08 * (i - 1), z, "o-", color=col, label=wg)
    a.set_xticks(range(3))
    e = E["snr_tertile_edges"]
    a.set_xticklabels([f"< {e[0]:.1f}", f"{e[0]:.1f}-{e[1]:.1f}", f"> {e[1]:.1f}"])
    a.set_xlabel("network SNR tertile")
    a.set_ylabel("z of mean V rank score (all bands)")
    a.axhline(0, color="0.6", lw=0.6)
    a.legend(frameon=False, fontsize=6.5)
    a.set_title("(B) by network SNR", fontsize=8)
    fig.suptitle("Post-hoc: what the on-source deficits depend on (negative z = quieter than fake times)", fontsize=9)
    fig.savefig(OUT / "explain.png", dpi=110)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["calib", "explain"]:
        globals()[w]()
