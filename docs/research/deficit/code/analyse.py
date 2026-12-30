"""Post-hoc, 2026-12-29: explanations A (template absorption) and B (selection) of the on-source deficits, from
perdet.npz and far.npz (<scratch>/deficit) -> ../explain.json.

Null throughout: "replicas", i.e. fake index k (1..300, or 1..150 for far) taking the on-source's place in every
detector-event at once; z = (on - median) / (1.4826 MAD) over replicas, p = rank of on among replicas.

uv run python docs/research/deficit/code/analyse.py"""
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WCODE = HERE.parents[1] / "wavelet" / "code"
sys.path.insert(0, str(WCODE))
import numpy as np  # noqa: E402

import lib  # noqa: E402

SCR = Path(os.environ.get("WAVELET", "/private/tmp/claude-501/s/888114121113/scratchpad/wavelet"))
DIN = SCR.parent / "deficit"
OUT = HERE.parent
PRM = json.loads((WCODE.parent / "params.json").read_text())
_lab = [re.match(r"L(\d) (\d+)-(\d+) Hz", s).groups() for s in lib.BAND_LABEL]
BLO = np.array([int(a) for _, a, _ in _lab])
BHI = np.array([int(b) for _, _, b in _lab])
BGROUPS = {"<32 Hz": BHI <= 32, "32-64 Hz": (BLO == 32) & (BHI == 64), "64-1024 Hz": (BLO >= 64) & (BHI <= 1024),
           "1024-2048 Hz": BLO == 1024, "0-256 Hz (L3 / L4 0-128)": (BLO == 0) & (BHI >= 128),
           "all": np.ones(lib.NB, bool)}
WGROUPS = {"post0": list(range(5)), "post50": list(range(5, 10)), "mirror": list(range(10, 15))}


def zp(on, rep, lower=True):
    med = np.nanmedian(rep)
    mad = 1.4826 * np.nanmedian(np.abs(rep - med))
    p = (np.sum(rep <= on if lower else rep >= on) + 1) / (np.sum(np.isfinite(rep)) + 1)
    return {"on": float(on), "null_median": float(med), "z": float((on - med) / mad), "p_low": float(p)}


def score_agg(S, mask_de, wl, bmask):
    """(301,) mean normal score over the chosen detector-events, windows, bands; row 0 = on-source."""
    x = S[mask_de][:, :, wl][:, :, :, bmask].astype(np.float32)
    return x.reshape(x.shape[0], x.shape[1], -1).mean((0, 2))


def main():
    d = np.load(DIN / "perdet.npz")
    names, ifos = d["names"], d["ifos"]
    nde = len(names)
    snr = np.array([PRM[n]["network_snr"] for n in names])
    res = {"n_detector_events": int(nde)}

    # ---- B1: broadband? per window group x band group, mean rank score (V, T3, T4, AD) ----
    allde = np.ones(nde, bool)
    tab = {}
    for st in ("sV", "sT3", "sT4", "sAD"):
        S = d[st]
        for wg, wl in WGROUPS.items():
            for bg, bm in BGROUPS.items():
                a = score_agg(S, allde, wl, bm)
                tab[f"{st[1:]} {wg} {bg}"] = zp(a[0], a[1:])
    res["B_broadband_scores"] = tab

    # ---- B2: shape of the deficit in |u'|: stacked on-source fraction per bin / fakes' median fraction ----
    # stacked histograms (detectors and events summed; stack.py's rows), replica k = fake k in every event
    import stack
    n = d["n"].astype(np.float64)
    a0, a1 = stack.OFF["bsum"]
    H = sum(np.asarray(stack.event_rows(nm)[:, a0:a1], np.float64).reshape(301, lib.NW, lib.NB, 3 + lib.NH)
            for nm in sorted(PRM))[..., 3:]                       # (301, NW, NB, NH)
    shape = {}
    for wg, wl in WGROUPS.items():
        for bg in ("all", "32-64 Hz", "1024-2048 Hz", "0-256 Hz (L3 / L4 0-128)"):
            h = H[:, wl][:, :, BGROUPS[bg]].sum((1, 2))         # (301, NH)
            fr = h / h.sum(1, keepdims=True)
            med = np.median(fr[1:], 0)
            # survival (|u'| > edge) on vs replicas: robust z per edge
            sv = 1 - np.cumsum(fr, 1)[:, :-1]
            zs = [zp(sv[0, k], sv[1:, k]) for k in range(lib.NH - 1)]
            shape[f"{wg} {bg}"] = {"frac_on": fr[0].tolist(), "frac_replica_median": med.tolist(),
                                   "ratio": (fr[0] / np.where(med > 0, med, np.nan)).tolist(),
                                   "survival_z": [z["z"] for z in zs], "survival_p_low": [z["p_low"] for z in zs]}
    res["B_shape"] = {"bins": lib.HIST.tolist(), "survival_edges": lib.HIST[1:-1].tolist(), "cells": shape}
    del H

    # ---- B3: by network SNR (tertiles of events), V and T3 scores, all bands and template-free cells ----
    q = np.quantile(snr[::2], [1 / 3, 2 / 3])
    groups = {"low SNR": snr < q[0], "mid SNR": (snr >= q[0]) & (snr < q[1]), "high SNR": snr >= q[1]}
    res["snr_tertile_edges"] = q.tolist()
    bysnr = {}
    for st in ("sV", "sT3", "sAD"):
        for g, m in groups.items():
            for wg, wl in WGROUPS.items():
                for bg in ("all", "1024-2048 Hz"):
                    a = score_agg(d[st], m, wl, BGROUPS[bg])
                    bysnr[f"{st[1:]} {g} {wg} {bg}"] = zp(a[0], a[1:])
    res["B_by_snr"] = bysnr

    # ---- A: template absorption. Expected relative deficit per detector-event cell (m = 1 direction):
    # x = E_cell / (E_total n_cell); m fitted directions -> m x. ----
    Et, Etot = d["Etpl"].astype(np.float64), d["Etot"].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = Et / Etot[:, None, None] / n                          # (nde, NW, NB)
    edges = [0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, np.inf]
    abs_bins = {}
    for st in ("sV", "sAD", "sT3"):
        S = d[st].astype(np.float32)                              # (nde, 301, NW, NB)
        for wg, wl in (("post", lib.POSTW), ("mirror", lib.MIRW), ("all", list(range(lib.NW)))):
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = np.zeros(x.shape, bool)
                m[:, wl] = (x[:, wl] >= lo) & (x[:, wl] < hi) & (n[:, wl] > 0)
                if m.sum() < 20:
                    continue
                a = (S * m[:, None]).sum((0, 2, 3)) / m.sum()
                abs_bins[f"{st[1:]} {wg} x in [{lo:g}, {hi:g})"] = {**zp(a[0], a[1:]), "cells": int(m.sum())}
        del S
    res["A_score_vs_template"] = abs_bins

    # stacked V shift vs the expected absorption, per window group x band group
    V = d["V"].astype(np.float64)                                 # (nde, 301, NW, NB)
    stk = {}
    for wg, wl in WGROUPS.items():
        for bg, bm in BGROUPS.items():
            w = n[:, wl][:, :, bm]
            v = V[:, :, wl][:, :, :, bm]
            ok = np.isfinite(v).all(1)
            num = np.nansum(np.where(ok[:, None], v * w[:, None], 0), (0, 2, 3))
            den = np.sum(np.where(ok, w, 0))
            on, rep = num[0] / den, num[1:] / den
            e1 = np.nansum(np.where(ok, Et[:, wl][:, :, bm] / Etot[:, None, None], 0)) / den
            stk[f"{wg} {bg}"] = {**zp(on, rep), "observed_shift": float(on - np.median(rep)),
                                 "expected_shift_m1": float(-e1), "expected_shift_m8": float(-8 * e1),
                                 "expected_shift_m15": float(-15 * e1)}
    res["A_stacked_V_vs_expected"] = stk
    del V

    # per detector-event: the mirror 32-64 Hz score vs template fraction there (rank correlation)
    from scipy.stats import spearmanr
    bm = BGROUPS["32-64 Hz"]
    for wg, wl in (("mirror", lib.MIRW), ("post0", list(range(5)))):
        s0 = d["sV"][:, 0][:, wl][:, :, bm].astype(np.float64).mean((1, 2))
        xx = np.nansum(Et[:, wl][:, :, bm], (1, 2)) / Etot
        rho, p = spearmanr(xx, s0)
        hi = xx > np.quantile(xx, 2 / 3)
        lo_ = xx < np.quantile(xx, 1 / 3)
        rep = d["sV"][:, 1:][:, :, wl][:, :, :, bm].astype(np.float64).mean((2, 3))     # (nde, 300)
        res[f"A_{wg}_32_64_per_de"] = {
            "spearman_rho_score_vs_template_frac": float(rho), "p": float(p),
            "mean_score_top_third_template": zp(s0[hi].mean(), rep[hi].mean(0)),
            "mean_score_bottom_third_template": zp(s0[lo_].mean(), rep[lo_].mean(0)),
            "template_frac_tertiles": np.quantile(xx, [1 / 3, 2 / 3]).tolist()}

    # ---- distance profile (far.npz) ----
    if (DIN / "far.npz").exists():
        import far
        F = np.load(DIN / "far.npz")["A"].astype(np.float64)       # (nde, nref, nwin, NB, 4)
        prof = {}
        for bg in ("all", "32-64 Hz", "1024-2048 Hz", "<32 Hz"):
            bm = BGROUPS[bg]
            G = F[:, :, :, bm].copy()                              # (nde, nref, nwin, nb, 4)
            ok = np.isfinite(G[..., 0]).all(1)                    # cell present at every reference time
            G = np.where(ok[:, None, ..., None], G, 0).sum((0, 3))  # (nref, nwin, 4)
            for k, lab in enumerate(far.DLAB):
                nn = G[:, k, 0]
                ent = {"V": zp(G[0, k, 1] / nn[0], G[1:, k, 1] / nn[1:]),
                       "frac_gt3_over_gauss": zp(G[0, k, 2] / nn[0] / 2.6998e-3, G[1:, k, 2] / nn[1:] / 2.6998e-3),
                       "frac_gt4_over_gauss": zp(G[0, k, 3] / nn[0] / 6.334e-5, G[1:, k, 3] / nn[1:] / 6.334e-5)}
                prof[f"{bg} | {lab}"] = ent
        # per-detector-event rank score of V (all bands) per distance window
        with np.errstate(invalid="ignore", divide="ignore"):
            Vd = F[..., 1].sum(-1) / F[..., 0].sum(-1)            # (nde, nref, nwin)
        from scipy.stats import rankdata
        from scipy.special import ndtri
        fin = np.isfinite(Vd)
        sc = np.where(fin, ndtri((rankdata(np.where(fin, Vd, -np.inf), axis=1) - 0.5) / Vd.shape[1]), np.nan)
        for k, lab in enumerate(far.DLAB):
            okk = fin[:, :, k].all(1)
            a = sc[okk, :, k].mean(0)
            prof[f"score V all | {lab}"] = {**zp(a[0], a[1:]), "detector_events": int(okk.sum())}
        res["B_distance"] = prof
    (OUT / "explain.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main()
    for k in ("B_broadband_scores", "A_stacked_V_vs_expected", "A_score_vs_template", "B_by_snr", "B_distance"):
        for kk, v in r.get(k, {}).items():
            if "z" not in v:
                print(f"{k[:6]} {kk:45s} " + "  ".join(f"{a} z {b['z']:6.2f} (on {b['on']:.4g} med {b['null_median']:.4g})"
                                                       for a, b in v.items()))
                continue
            print(f"{k[:6]} {kk:45s} z {v['z']:6.2f} p {v['p_low']:.3f}" +
                  (f"  obs {v['observed_shift']:+.4f} exp m1/8/15 {v['expected_shift_m1']:+.4f} "
                   f"{v['expected_shift_m8']:+.4f} {v['expected_shift_m15']:+.4f}" if "observed_shift" in v else "")
                  + (f" cells {v['cells']}" if "cells" in v else ""))
    for k in [k for k in r if k.startswith("A_") and k.endswith("per_de")]:
        print(k, json.dumps(r[k]))
    for k, v in r["B_shape"]["cells"].items():
        print("shape", k, np.round(v["ratio"], 3), "surv z", np.round(v["survival_z"], 2))
