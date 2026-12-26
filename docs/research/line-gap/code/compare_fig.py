"""Before/after of the cross-event results: the stack-1 383-531 Hz row and the per-detector-event band p (stacks prep
maps, v1.0 and v1.1), the global stack p values, and the leftover p uniformity (combine summaries).
-> docs/research/line-gap/before_after.{png,json}

uv run python docs/research/line-gap/code/compare_fig.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parents[2]
OUT = D / "line-gap"
SCR = Path("/private/tmp/claude-501/s/888114121113/scratchpad")
MAPS = {"v1.0": SCR / "stacks/maps", "v1.1": SCR / "line-gap/stacks_maps"}
STK = {"v1.0": D / "stacks", "v1.1": D / "stacks/v1"}
CMB = {"v1.0": D / "combine", "v1.1": D / "combine/v1"}
ROWS = {"383-531 Hz": 9, "276-383 Hz": 8}
C = {"v1.0": "#d0702a", "v1.1": "#2a6fb0"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def band_p(maps, row, tsel):
    """per detector-event: p of the on-source band power (mean over the time bins tsel) against the 1500 fake times"""
    out = {}
    for p in sorted(maps.glob("*.npz")):
        z = np.load(p)
        for ifo in z["ifos"]:
            c = z[f"{ifo}_cells1"][:, tsel, row].astype(float)
            m = np.nanmean(c, axis=1)
            on, null = m[0], m[1:][np.isfinite(m[1:])]
            if np.isfinite(on) and len(null):
                out[f"{z['event']} {ifo}"] = ((1 + np.sum(null >= on)) / (1 + len(null)), on / np.mean(null))
    return out


res = {}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
z0 = np.load(STK["v1.0"] / "results_full.npz")
T = z0["T1"]
tc = 0.5 * (T[1:] + T[:-1])
tsel = np.ones(len(tc), bool)
for v in ("v1.0", "v1.1"):
    z = np.load(STK[v] / "results_full.npz")
    r = json.loads((STK[v] / "results_full.json").read_text())
    res[v] = {"stacks": {k: {"zmax": r["stacks"][k]["zmax"], "p_global": r["stacks"][k]["p_global"],
                             "p_global_deficit": r["stacks"][k]["p_global_deficit"],
                             "argmax_cell": r["stacks"][k]["argmax_cell"]}
                         for k in ("s1_all", "s2_all")}, "n_det": r["n_det"]}
    rn = STK[v] / "results_noviolin.json"
    if rn.exists():
        rr = json.loads(rn.read_text())
        res[v]["stacks_noviolin"] = {k: {"zmax": rr["stacks"][k]["zmax"], "p_global": rr["stacks"][k]["p_global"]}
                                     for k in ("s1_all", "s2_all")}
    gp = {k: s["p_global"] for k, s in r["stacks"].items()}
    res[v]["groups_min_p"] = min(gp.values())
    for name, i in ROWS.items():
        ratio = z["s1_all_on"][:, i] / z["s1_all_mu"][:, i]
        res[v][f"row {name} on/null mean, -2..+1 s"] = float(np.mean(ratio))
        res[v][f"row {name} max z"] = float(np.nanmax(z["s1_all_z"][:, i]))
        ax[0].plot(np.arange(len(tc)), 100 * (ratio - 1), color=C[v], lw=1.2 if i == 9 else 0.8,
                   ls="-" if i == 9 else "--", label=f"{v}, {name}")
    if MAPS[v].exists():
        bp = band_p(MAPS[v], 9, tsel)
        p = np.array([x[0] for x in bp.values()])
        res[v]["band 383-531 Hz per detector-event"] = {"n": len(p), "p<0.05": int(np.sum(p < 0.05)),
                                                         "expected": 0.05 * len(p),
                                                         "worst": sorted(bp.items(), key=lambda kv: kv[1][0])[:6]}
        ax[1].plot(np.sort(p), np.arange(1, len(p) + 1) / len(p), color=C[v], drawstyle="steps-post",
                   label=f"{v}: {int(np.sum(p < 0.05))}/{len(p)} at p<0.05")
    cs = CMB[v] / "summary.json"
    if cs.exists():
        s = json.loads(cs.read_text())
        res[v]["leftover_p"] = {k: s["p"][k] for k in ("ungated", "naive", "amp", "lin", "lin_01") if k in s["p"]}
        for k, ls in (("naive", "--"), ("lin", "-")):
            if k in s["p_per_event"]:
                p = np.sort(list(s["p_per_event"][k].values()))
                ax[2].plot(p, np.arange(1, len(p) + 1) / len(p), color=C[v], ls=ls, drawstyle="steps-post",
                           label=f"{v} {k} (KS p {s['p'][k]['ks_p']:.2f})")
ticks = [k for k, t in enumerate(tc) if np.any(np.isclose(t, (-1.75, -0.3, 0.3, 0.875), atol=0.03))]
k0 = int(np.argmin(np.abs(tc)))
ticks = sorted(ticks + [k0])
ax[0].set_xticks(ticks, [f"{tc[k]:.2g}" if k != k0 else "0" for k in ticks])
ax[0].axhline(0, color="0.6", lw=0.5)
ax[0].set_xlabel("time bin centre [s from merger] (stack 1, non-uniform bins)")
ax[0].set_ylabel("stacked on-source / null mean − 1 [%]")
ax[0].legend(fontsize=6)
ax[0].set_title("stack 1, violin rows", fontsize=8)
ax[1].plot([0, 1], [0, 1], color="0.6", lw=0.5)
ax[1].set_xlabel("p (383–531 Hz, −2…+1 s, per detector-event)")
ax[1].set_ylabel("ECDF")
ax[1].legend(fontsize=6)
ax[1].set_title("per detector-event band p", fontsize=8)
ax[2].plot([0, 1], [0, 1], color="0.6", lw=0.5)
ax[2].set_xlabel("leftover p (per event)")
ax[2].legend(fontsize=6)
ax[2].set_title("leftover p uniformity", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "before_after.png", dpi=100)
(OUT / "before_after.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
