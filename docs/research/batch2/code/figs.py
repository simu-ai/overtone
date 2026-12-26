"""Figures of the batch2 report: reproduction of the LVK template on the raw data (reproduction.png), raw path vs
pipeline on the 39 earlier events (validation.png), transient-mask gating per run (gating.png); plus table.json
(per-event raw-path summary rows).

uv run python docs/research/batch2/code/figs.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/thijs/Projects/overtone")
RAW = ROOT / "data/raw"
OUT = ROOT / "docs/research/batch2"
SUB = ROOT / "docs/research/subsets"
P = json.loads((SUB / "params.json").read_text())
RUNS = ["O1", "O2", "O3a", "O3b", "O4a"]
COL = dict(zip(RUNS, ["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#dd8452"]))
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def rows():
    out = []
    for p in sorted(RAW.glob("*-raw_summary.json")):
        s = json.loads(p.read_text())
        e = s["event"]
        old = (ROOT / f"data/runs/{e}-lvk_summary.json")
        pipe = json.loads(old.read_text()) if old.exists() else None
        out.append({"event": e, "run": P[e]["run"], "snr_pub": s["published"]["snr"], "snr_raw": s["network_snr"],
                    "snr_sample": s["sample_network_mf_snr"], "A": s["amplitude"],
                    "snr_pipe": pipe["network_snr"] if pipe else None,
                    "A_pipe": pipe.get("signal_amplitude") if pipe else None,
                    "label": s["provenance"]["label"], "cropped": s["cropped"], "duration": s["duration"],
                    "gates_H1": s["n_gates_H1"], "gates_L1": s["n_gates_L1"],
                    "zeroed_H1": s["fraction_zeroed_H1"], "zeroed_L1": s["fraction_zeroed_L1"],
                    "max_abs_H1": s["max_abs_H1"], "max_abs_L1": s["max_abs_L1"], "seconds": s["seconds"]})
    return out


def reproduction(R):
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 2.9))
    for r in R:
        c = COL[r["run"]]
        ax[0].scatter(r["snr_pub"], r["snr_raw"] / r["snr_pub"], s=10, color=c)
        if r["snr_sample"]:
            ax[1].scatter(r["snr_sample"], r["snr_raw"] / r["snr_sample"], s=10, color=c)
        ax[2].scatter(r["snr_pub"], r["A"], s=10, color=c)
    ax[0].set(xscale="log", xlabel="published network SNR", ylabel="raw-path template SNR / published")
    ax[1].set(xscale="log", xlabel="max-L sample's network matched-filter SNR (PE file)",
              ylabel="raw-path SNR / sample SNR")
    ax[2].set(xscale="log", xlabel="published network SNR", ylabel="common amplitude A")
    for a in ax:
        a.axhline(1, color="k", lw=0.6)
    for k, c in COL.items():
        ax[2].scatter([], [], color=c, s=10, label=k)
    ax[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "reproduction.png", dpi=110)


def validation():
    v = json.loads((SUB / "validate.json").read_text())
    T, bands = v["scales"], v["bands"]
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
    for k, (key, title, cm, lim) in enumerate((("corr_on_L", "corr. of per-detector-event L, raw vs pipeline",
                                                 "viridis", (0, 1)),
                                                ("sd_det_ratio_median", "fake spread per detector-event, raw / pipeline (median)",
                                                 "RdBu_r", (0.8, 1.2)),
                                                ("sd_stack_ratio", "null sd of the 78-detector stack, raw / pipeline",
                                                 "RdBu_r", (0.8, 1.2)))):
        a = np.array(v[key])
        im = ax[k].imshow(a.T, origin="lower", aspect="auto", cmap=cm, vmin=lim[0], vmax=lim[1])
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                ax[k].text(i, j, f"{a[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                           color="k")
        ax[k].set_xticks(range(len(T)), [f"{t:g}" for t in T])
        ax[k].set_yticks(range(len(bands)), bands)
        ax[k].set(xlabel="T (s)", title=title)
        ax[k].title.set_fontsize(7)
        plt.colorbar(im, ax=ax[k], fraction=0.05)
    fig.tight_layout()
    fig.savefig(OUT / "validation.png", dpi=110)


def gating(R):
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.7))
    for i, run in enumerate(RUNS):
        g = [r[f"gates_{d}"] / (r["duration"] / 3600) for r in R if r["run"] == run for d in ("H1", "L1")]
        z = [100 * r[f"zeroed_{d}"] for r in R if r["run"] == run for d in ("H1", "L1")]
        x = i + 0.15 * np.random.default_rng(i).standard_normal(len(g))
        ax[0].scatter(x, g, s=6, color=COL[run])
        ax[1].scatter(x, z, s=6, color=COL[run])
    for a, lab in zip(ax, ("transient-mask gates per hour", "% of the span zeroed")):
        a.set_xticks(range(len(RUNS)), RUNS)
        a.set(yscale="log", ylabel=lab)
    fig.tight_layout()
    fig.savefig(OUT / "gating.png", dpi=110)


if __name__ == "__main__":
    R = rows()
    (OUT / "table.json").write_text(json.dumps(R, indent=0))
    reproduction(R)
    if (SUB / "validate.json").exists():
        validation()
    gating(R)
    x = np.array([r["snr_raw"] / r["snr_pub"] for r in R])
    A = np.array([r["A"] for r in R])
    print(len(R), "events; SNR ratio median", np.median(x).round(3), "range", x.min().round(3), x.max().round(3),
          "; A median", np.median(A).round(3), "range", A.min().round(3), A.max().round(3))
