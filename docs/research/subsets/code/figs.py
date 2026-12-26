"""Figures of the subsets report from results_<which>.{json,npz}: pvalues.png (all tests' p against the null band),
best.png (z map of the best subset test and rho map of the best trend), sensitivity.png.

uv run python docs/research/subsets/code/figs.py [raw]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parents[1]
W = sys.argv[1] if len(sys.argv) > 1 else "raw"
R = json.loads((D / f"results_{W}.json").read_text())
A = np.load(D / f"results_{W}.npz")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def pvalues():
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    p = np.sort(A["test_p"])
    n = len(p)
    q = A["null_sorted_p_q"]
    r = np.arange(1, n + 1)
    ax.fill_between(r, q[0], q[2], color="0.85", label="null 5–95 % (fake-merger draws)")
    ax.plot(r, q[1], color="0.5", lw=0.8, label="null median")
    ax.plot(r, p, "o", ms=2.5, color="#c44e52", label=f"on-source ({n} tests)")
    ax.set(yscale="log", xlabel="rank", ylabel="test p (own max-over-cells null)",
           title=f"{W}: {len(R['events'])} events, global p = {R['global']['p_global']:.2f}")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(D / f"pvalues_{W}.png", dpi=110)


def best():
    tests = R["tests"]
    bs = min((v["p"], k) for k, v in tests.items() if k.startswith("subset"))[1]
    bt = min((v["p"], k) for k, v in tests.items() if k.startswith("trend"))[1]
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.0))
    for a, k, arr, lab, lim in ((ax[0], bs, A[bs.replace("|", "__") + "__z"], "z", 4),
                                (ax[1], bt, A[bt.replace("|", "__") + "__rho"], "Spearman rho", 0.4)):
        im = a.imshow(arr.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
        a.set_xticks(range(len(R["scales"])), [f"{t:g}" for t in R["scales"]])
        a.set_yticks(range(len(R["bands"])), R["bands"])
        a.set(xlabel="T (s)", title=f"{k}  (p = {tests[k]['p']:.3f})")
        a.title.set_fontsize(7)
        plt.colorbar(im, ax=a, fraction=0.05, label=lab)
    fig.tight_layout()
    fig.savefig(D / f"best_{W}.png", dpi=110)


def sensitivity():
    rows = R["sensitivity"]["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.0), sharey=True)
    for a, sub in zip(ax, ("total_mass_source:mid", "all")):
        for kind, c in (("broadband", "k"), ("band1", "#4c72b0"), ("band3", "#55a868"), ("band6", "#c44e52"),
                        ("band8", "#8172b2")):
            rr = [r for r in rows if r["subset"] == sub and r["kind"] == kind]
            T = [r["T_inj"] for r in rr]
            name = "broadband" if kind == "broadband" else R["bands"][int(kind[4:])] + " Hz"
            a.plot(T, [100 * (r["x50_local"] or np.nan) for r in rr], "-o", ms=2.5, color=c, label=name)
            a.plot(T, [100 * (r["x50_global"] or np.nan) for r in rr], "--", color=c, lw=0.8)
        n = rr[0]["n_events"]
        a.set(xscale="log", yscale="log", xlabel="T_inj (s)", title=f"{sub} ({n} events)")
    ax[0].set_ylabel("x50: post-merger power excess (%)\nsolid: local p < 0.01, dashed: global")
    ax[1].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(D / f"sensitivity_{W}.png", dpi=110)


pvalues()
best()
sensitivity()
