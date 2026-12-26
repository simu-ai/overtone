"""Combine-prep analysis: mask summary, calibrated leftover p, recombination, the depletion profile. Reads
data/runs/<EVENT>-lvk_{mask.json,null.npz,summary.json}; writes docs/research/combine/{summary.json,masks.png,
pvalues.png,depletion.png}.

uv run python docs/research/combine/code/analyse.py"""
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, kstest

import runs
from overtone.pipeline import combine_leftover

HERE = Path(__file__).resolve().parents[1]
# COMBINE_OUT: output directory (default docs/research/combine; the line-gap re-run writes combine/v1)
HERE = Path(os.environ.get("COMBINE_OUT", HERE))
HERE.mkdir(parents=True, exist_ok=True)
H1C, L1C = "#d6604d", "#4393c3"
VARIANTS = ("naive", "amp", "lin", "lin_time", "lin_02", "lin_01", "own")
BINS = ((0.0, 0.006), (0.006, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, 2.0),
        (2.0, 4.0))


def fisher(p):
    p = np.asarray(p)
    return float(chi2.sf(-2 * np.sum(np.log(p)), 2 * len(p)))


def pval(x, null):
    return float((1 + np.sum(null >= x)) / (1 + len(null)))


def keep_mask(z, protect, half=256.0, margin=8.0):
    """Injections whose template support stays ``margin`` s inside the +-``half`` s scan span (combine.injection_null's
    scan_margin, added after the production run: applied here instead)."""
    shift = z["t_inj"] - float(z["t_on"])
    return (shift + protect[0] > -half + margin) & (shift + protect[1] < half - margin)


def null_of(z, v):
    """The injection null of variant v (edge injections dropped)."""
    k = z["_keep"]
    if v == "own":
        return z["rho2_own"][k[z["select_index"]]]
    return z[f"rho2_{v}"][k]


def load():
    ev = runs.all_events()
    S = {e: json.loads((runs.RUNS / f"{e}-lvk_summary.json").read_text()) for e in ev}
    M = {e: json.loads((runs.RUNS / f"{e}-lvk_mask.json").read_text()) for e in ev}
    N = {}
    for e in ev:
        p = runs.RUNS / f"{e}-lvk_null.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                N[e] = {k: z[k] for k in z.files}
            N[e]["_keep"] = keep_mask(N[e], M[e]["protect"])
            for v in VARIANTS[1:]:
                if f"rho2_{v}" in N[e]:
                    N[e][f"p_{v}"] = pval(float(N[e]["rho2_on"]), null_of(N[e], v))
    return ev, S, M, N


def main():
    ev, S, M, N = load()
    out = {"events": len(ev), "with_null": len(N)}
    # ---- mask table
    rows = []
    for e in ev:
        m = M[e]
        r = {"event": e}
        for i in ("H1", "L1"):
            fl = m[i]["flags"]
            top = max(fl, key=lambda f: f["peak_z"]) if fl else None
            near = [f for f in fl if abs(f["start"]) < 32 or abs(f["end"]) < 32]
            r[i] = {"fraction_zeroed": m[i]["fraction_zeroed"], "gates": m[i]["n_gates"],
                    "protected_zeroed": m[i]["fraction_zeroed_protected"], "zeroed_32s": m[i]["fraction_zeroed_32s"],
                    "loudest_z": top["peak_z"] if top else None, "loudest_t": top["start"] if top else None,
                    "near": [(round(f["start"], 2), round(f["end"], 2), round(f["peak_z"], 1), f["in_zone"])
                             for f in near if f["peak_z"] > 5 or f["peak_power"] > 3]}
        rows.append(r)
    out["mask"] = rows
    fz = np.array([[r[i]["fraction_zeroed"] for i in ("H1", "L1")] for r in rows])
    out["mask_fraction_median"] = float(np.median(fz))
    out["mask_fraction_max"] = [rows[int(np.argmax(fz[:, k]))]["event"] for k in range(2)], fz.max(axis=0).tolist()
    # ---- p values
    P = {v: {} for v in ("ungated",) + VARIANTS}
    for e in ev:
        P["ungated"][e] = S[e]["leftover_p"]
        if e in N:
            P["naive"][e] = float(N[e]["p_naive"])
            for v in VARIANTS[1:]:
                if f"p_{v}" in N[e]:
                    P[v][e] = float(N[e][f"p_{v}"])
    stats = {}
    for v, d in P.items():
        if not d:
            continue
        p = np.array(list(d.values()))
        stats[v] = {"n": len(p), "ks_p": float(kstest(p, "uniform").pvalue), "min": float(p.min()),
                    "median": float(np.median(p)), "below_0.05": int(np.sum(p < 0.05)), "fisher_p": fisher(p),
                    "fisher_low_p": fisher(1 - p + 1 / 101)}
    out["p"] = stats
    out["p_per_event"] = {v: d for v, d in P.items()}
    # ---- null medians, on-source ratios, recombination with the injection null
    shift, ratio, comb = {}, {}, {}
    for v in VARIANTS:
        sh, ra, evs = [], [], {}
        for e, z in N.items():
            null = z["null_naive"] if v == "naive" else (null_of(z, v) if f"rho2_{v}" in z else None)
            if null is None or len(null) == 0:
                continue
            sh.append(np.median(null) / np.median(z["null_naive"]))
            ra.append(float(z["rho2_on"]) / np.median(null))
            evs[e] = {"rho2_mean": float(z["rho2_on"]), "null_rho2": null}
        if not ra:
            continue
        shift[v] = {"null_median_over_naive": float(np.median(sh)), "q10_q90": np.quantile(sh, (0.1, 0.9)).tolist()}
        ratio[v] = {"median": float(np.median(ra)), "below_1": int(np.sum(np.array(ra) < 1)), "n": len(ra)}
        c = combine_leftover(evs)
        comb[v] = {k: c[k] for k in ("stacked_z_mean", "stacked_p", "fisher_p", "n_events")}
    out["null_shift"], out["on_ratio"], out["combine_leftover"] = shift, ratio, comb
    # ---- linear-emulation diagnostics
    diag = {}
    for v in ("lin", "lin_time", "lin_02", "lin_01"):
        q = [float(z[f"proj_on_{v}"]) / float(np.mean(z[f"proj_{v}"])) for z in N.values() if f"proj_{v}" in z]
        m = [int(z[f"m_{v}"]) for z in N.values() if f"m_{v}" in z]
        if q:
            diag[v] = {"proj_on_over_inj_median": float(np.median(q)), "m_median": float(np.median(m)),
                       "m_range": [int(min(m)), int(max(m))]}
    sel = [(float(z["on_score_run"]) - float(z["on_score_median"]),
            float(np.median(z["score_pick_own"] - z["score_median_own"]))) for z in N.values()
           if "on_score_run" in z]
    if sel:
        # profiled log-likelihood above the median posterior draw: the run's max-L sample on-source, and the best
        # of the draws at the injections
        diag["own_on_run_minus_median"] = float(np.median([a for a, _ in sel]))
        diag["own_inj_pick_minus_median"] = float(np.median([b for _, b in sel]))
        diag["own_on_run_beats_all"] = int(sum(float(z["on_score_run"]) > float(z["on_score_max"]) for z in N.values()
                                               if "on_score_run" in z))
    out["diagnostics"] = diag
    out["injections_kept"] = {"median": float(np.median([z["_keep"].sum() for z in N.values()])),
                              "min": int(min(z["_keep"].sum() for z in N.values()))}
    # ---- depletion profile
    prof = []
    for e, z in N.items():
        d = np.abs(z["centres"] - float(z["t_on"]))
        med = np.median(z["null_naive"])
        prof.append([np.median(z["netmax_all"][(d >= a) & (d < b)]) / med for a, b in BINS])
    prof = np.array(prof)
    out["depletion_profile"] = {"bins": BINS, "median": np.median(prof, axis=0).tolist(),
                                "frac_below_1": np.mean(prof < 1, axis=0).tolist()}
    asym = json.loads((HERE / "asymmetry.json").read_text())
    Rv = np.array([asym[e][i]["R"] for e in asym for i in ("H1", "L1")])
    Re = np.array([asym[e][i]["R_err"] for e in asym for i in ("H1", "L1")])
    w = 1 / Re ** 2
    out["asymmetry"] = {"R_weighted_mean": float(np.sum(w * Rv) / np.sum(w)), "err": float(1 / np.sqrt(np.sum(w))),
                        "R_median": float(np.median(Rv))}
    (HERE / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    figures(ev, S, M, N, P, prof)
    return out


def figures(ev, S, M, N, P, prof):
    # 1. masks
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    x = np.arange(len(ev))
    for i, c, mk in (("H1", H1C, "o"), ("L1", L1C, "s")):
        ax.semilogy(x, [max(M[e][i]["fraction_zeroed"], 1e-4) * 100 for e in ev], mk, color=c, ms=4, label=i)
    near = [k for k, e in enumerate(ev) if any(
        any((abs(f["start"]) < 32 or abs(f["end"]) < 32) and f["peak_z"] > 5 and f["gated"] for f in M[e][i]["flags"])
        for i in ("H1", "L1"))]
    ax.plot(near, [0.012] * len(near), "k^", ms=5, label="gated transient within ±32 s")
    ax.set(xlabel="event (GPS order)", ylabel="samples zeroed [%]", title="transient mask: fraction of the span gated")
    ax.set_xticks(x[::4])
    ax.set_xticklabels([ev[k][:8] for k in x[::4]], rotation=45, fontsize=7)
    ax.legend(fontsize=7, loc="upper left")
    ax = axes[1]
    e = "GW191204_171526"
    r = runs.load(e)
    from masks import window_from
    from overtone.pipeline import whiten_full
    seg = r.event.segments["H1"]
    f, Pw = r.psd("H1")
    xw = whiten_full(r.residual("H1"), seg.fs, f, Pw)
    t = seg.t0 + seg.times - r.gps
    k = (t > -14) & (t < 2)
    wnd = window_from(M[e], "H1", t[k])
    nk = (k.sum() // 16) * 16
    env = np.abs(xw[k][:nk]).reshape(-1, 16).max(axis=1)              # max over 16-sample blocks
    ax.plot(t[k][:nk:16], env, color="0.5", lw=0.6, label="|whitened residual| (full band; 4 ms max)")
    j = int(np.argmax(env))
    ax.plot(t[k][:nk:16][j], env[j], "v", color="0.3", ms=4)
    ax.annotate(f"{env[j]:.0f}σ", (t[k][:nk:16][j], env[j]), xytext=(4, -2), textcoords="offset points", fontsize=7)
    ax.plot(t[k], wnd * 100, color="k", lw=1, label="gate window × 100")
    ax.axvspan(-1, 0.5, color="#fdb863", alpha=0.4, label="merger zone (never zeroed)")
    ax.axvspan(*r.protect, color="0.9", zorder=0, label="protected window")
    ax.set_yscale("symlog", linthresh=10)
    ax.set(xlabel="t − merger [s]", ylabel="σ", title=f"{e} H1", ylim=(0, 3e4))
    ax.legend(fontsize=6, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / "masks.png", dpi=110)
    plt.close(fig)
    # 2. p values
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    styles = {"ungated": ("0.6", "--", "naive, no mask (batch report)"), "naive": ("k", "-", "naive, masked"),
              "amp": ("#8c510a", "-", "injection null: amplitude refit only"),
              "lin": ("#01665e", "-", "injection null: linear, λ > 0.5"),
              "lin_01": ("#5ab4ac", "-", "injection null: linear, λ > 0.1")}
    for v, (c, ls, lab) in styles.items():
        p = np.sort(np.array(list(P[v].values())))
        if not len(p):
            continue
        ks = kstest(p, "uniform").pvalue
        ax.step(np.r_[0, p, 1], np.r_[0, np.arange(1, len(p) + 1) / len(p), 1], where="post", color=c, ls=ls,
                label=f"{lab} (KS p = {ks:.1g})")
    n = len(P["naive"]) or len(P["ungated"])
    band = 1.36 / np.sqrt(n)
    xx = np.linspace(0, 1, 2)
    ax.plot(xx, xx, color="0.5", lw=1)
    ax.fill_between(xx, xx - band, xx + band, color="0.9")
    ax.set(xlabel="leftover p (network)", ylabel="fraction of events", xlim=(0, 1), ylim=(0, 1),
           title=f"leftover p over {n} events: naive vs injection-calibrated")
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "pvalues.png", dpi=110)
    plt.close(fig)
    # 3. depletion profile and null shift
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    mids = [np.sqrt(max(a, 0.003) * b) for a, b in BINS]
    for row in prof:
        ax.plot(mids, row, color="0.8", lw=0.6)
    ax.plot(mids, np.median(prof, axis=0), "k-o", ms=4, label="median over events")
    ax.axhline(1, color="0.5", lw=1)
    ax.set_xscale("log")
    ax.set(xlabel="|window − merger| [s] (first point: the on-source window)", ylabel="ρ² / off-source median",
           title="leftover ρ² near the merger (masked residual)", ylim=(0, 2.5))
    ax.legend(fontsize=7)
    ax = axes[1]
    snr = np.array([S[e]["network_snr"] for e in N])
    for v, c, lab in (("amp", "#8c510a", "amplitude refit"), ("lin", "#01665e", "linear λ > 0.5"),
                      ("lin_01", "#5ab4ac", "linear λ > 0.1")):
        y = [np.median(null_of(z, v)) / np.median(z["null_naive"]) for z in N.values()]
        ax.plot(snr, y, "o", color=c, ms=4, label=f"injection null median ({lab})")
    y = [float(z["rho2_on"]) / np.median(z["null_naive"]) for z in N.values()]
    ax.plot(snr, y, "kx", ms=5, label="on-source ρ²")
    ax.axhline(1, color="0.5", lw=1)
    ax.set(xlabel="network SNR (LVK template on our data)", ylabel="÷ naive off-source median",
           title="what the fit removes: injections vs on-source")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(HERE / "depletion.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    o = main()
    print(json.dumps({k: o[k] for k in ("with_null", "p", "null_shift", "on_ratio", "combine_leftover", "diagnostics",
                                        "depletion_profile", "asymmetry")}, indent=1, default=float))
