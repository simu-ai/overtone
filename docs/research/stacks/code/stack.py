"""Stacks of the merger-aligned time-frequency cells (prep.py) over events and detectors, their off-source nulls,
groups, sanity injections and the expected fit deficit.

uv run python docs/research/stacks/code/stack.py
uv run python docs/research/stacks/code/stack.py [noviolin|full]
Output: docs/research/stacks/results_<variant>.{json,npz}"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np

import lib

SCR = Path(os.environ.get("STACKS_SCR", "/private/tmp/claude-501/s/888114121113/scratchpad/stacks/maps"))
OUT = HERE.parent
# STACKS_OUT: results directory (default docs/research/stacks; the line-gap re-run writes stacks/v1)
OUT = Path(os.environ.get("STACKS_OUT", OUT))
OUT.mkdir(parents=True, exist_ok=True)
PARAMS = json.loads((HERE.parent / "params.json").read_text())
N_NULL = 5000
M_FIT = (1, 8, 15)        # fitted directions for the expected deficit: our amplitude refit; LVK max-L (lin ~8, lin_01 ~15)
RHO = (0, 1, 2, 3, 4, 5, 6, 8, 10)
# variant "noviolin": cells whose band overlaps the violin-mode region are dropped (the line models mis-track the
# violin lines across the protected window: GW190517 H1 and stacks/README in the report); "full": every cell
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "noviolin"
VIOLIN = (495.0, 520.0)


def load():
    det = []
    for p in sorted(SCR.glob("*.npz")):
        z = np.load(p)
        name = str(z["event"])
        for ifo in z["ifos"]:
            g = lambda k: z[f"{ifo}_{k}"]
            det.append({"event": name, "ifo": str(ifo), "cells1": g("cells1"), "cells2": g("cells2"),
                        "tpl1": g("tpl1"), "tpl2": g("tpl2"), "norm1": g("norm1"), "norm2": g("norm2"),
                        "alocal1": g("alocal1"), "alocal2": g("alocal2"), "fedges1": g("fedges1"),
                        "fedges2": g("fedges2"), "t_m": float(g("t_m")), "fs": float(g("fs")),
                        "t_local0": float(g("t_local0")), "w_local": g("w_local"), "s_energy": float(g("s_energy"))})
            for k in ("1", "2"):
                fe = det[-1][f"fedges{k}"]
                drop = (fe[1:] > VIOLIN[0]) & (fe[:-1] < VIOLIN[1]) if VARIANT == "noviolin" else np.zeros(len(fe) - 1, bool)
                det[-1][f"drop{k}"] = drop
                if drop.any():
                    c = det[-1][f"cells{k}"].copy()
                    c[..., drop] = np.nan
                    det[-1][f"cells{k}"] = c
    return det


def stack(det, sel, g, null_idx):
    """On-source stack (nanmean over the selected detector-events) and N_NULL null stacks. null_idx: {event:
    (N_NULL,) fake row indices}. Returns on (nt, nf), null (N, nt, nf), count of contributing detectors on-source."""
    on_s, on_n, nu_s, nu_n = 0, 0, 0, 0
    for d in det:
        if d["event"] not in sel:
            continue
        c = d[f"cells{g}"]
        on = c[0].astype(np.float64)
        on_s = on_s + np.nan_to_num(on)
        on_n = on_n + np.isfinite(on)
        nu = c[1 + null_idx[d["event"]]].astype(np.float64)
        nu_s = nu_s + np.nan_to_num(nu)
        nu_n = nu_n + np.isfinite(nu)
    with np.errstate(invalid="ignore", divide="ignore"):
        return on_s / on_n, nu_s / nu_n, on_n


def zstats(on, null, two_sided=False):
    mu, sd = np.nanmean(null, axis=0), np.nanstd(null, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_on, z_nu = (on - mu) / sd, (null - mu) / sd
    f = (lambda a: np.abs(a)) if two_sided else (lambda a: a)
    zmax_on = float(np.nanmax(f(z_on)))
    zmax_nu = np.nanmax(f(z_nu).reshape(len(null), -1), axis=1)
    zmin_on = float(np.nanmin(z_on))
    zmin_nu = np.nanmin(z_nu.reshape(len(null), -1), axis=1)
    p_cell = (1 + np.sum(null >= on[None], axis=0)) / (1 + len(null))
    return {"mu": mu, "sd": sd, "z": z_on, "p_cell": p_cell, "zmax": zmax_on,
            "p_global": float((1 + np.sum(zmax_nu >= zmax_on)) / (1 + len(null))),
            "zmin": zmin_on, "p_global_deficit": float((1 + np.sum(zmin_nu <= zmin_on)) / (1 + len(null))),
            "zmax_null_q": [float(q) for q in np.quantile(zmax_nu, (0.5, 0.9, 0.99, 0.999))],
            "zmax_null": zmax_nu}


def inject_cells(d, g, kind, rho):
    """On-source cells of detector-event d with a whitened injection of SNR rho added (local analytic signals)."""
    par = PARAMS[d["event"]]
    fs, t_m, tl0 = d["fs"], d["t_m"], d["t_local0"]
    A = d[f"alocal{g}"]
    nl = A.shape[1]
    nb = 1 << int(np.ceil(np.log2(nl + 8 * fs)))
    t = tl0 + np.arange(nb) / fs - t_m          # s from the merger, buffer starts at the local start
    if kind == "ringdown":
        s = lib.ringdown(t, par["f220"], par["tau220"], 0.0)
    elif kind == "burst":
        s = lib.sine_gaussian(t, 250.0, 8.0, 0.02)
    else:
        raise ValueError(kind)
    S = np.fft.rfft(rho * s)
    FE = d[f"fedges{g}"]
    TE = lib.T1 if g == "1" else lib.T2 * par["M_s"]
    w = d["w_local"].astype(np.float64)
    Cw = (np.r_[0, np.cumsum(w * w)], np.r_[0, np.cumsum((w < 0.5).astype(np.float64))])
    idx = lib.bin_index(np.array([t_m - tl0]), TE, fs, 0.0, nl)
    out = np.full((len(TE) - 1, len(FE) - 1), np.nan)
    for b in range(len(FE) - 1):
        nm = d[f"norm{g}"][b]
        if not np.isfinite(nm):
            continue
        a = A[b].astype(np.complex128)
        if rho:
            a = a + lib.analytic(S, nb, fs, FE[b], FE[b + 1])[:nl] / np.sqrt(nm)
        C = np.r_[0, np.cumsum(a.real ** 2 + a.imag ** 2)]
        out[:, b] = lib.cells_from_cumsum(C, Cw, idx)[0]
    out[:, d[f"drop{g}"]] = np.nan
    return out


def main():
    det = load()
    events = sorted({d["event"] for d in det}, key=lambda e: PARAMS[e]["gps"])
    n_fake = {d["event"]: d["cells1"].shape[0] - 1 for d in det}
    rng = np.random.default_rng(5)
    nidx = {e: rng.integers(0, n_fake[e], N_NULL) for e in events}
    Mt = np.array([PARAMS[e]["total_mass"] for e in events])
    chi = np.array([PARAMS[e]["chi_eff"] for e in events])
    groups = {"all": events,
              "heavy": [e for e, m in zip(events, Mt) if m > np.median(Mt)],
              "light": [e for e, m in zip(events, Mt) if m <= np.median(Mt)],
              "chi_high": [e for e, c in zip(events, chi) if c > np.median(chi)],
              "chi_low": [e for e, c in zip(events, chi) if c <= np.median(chi)],
              "O1O2": [e for e in events if PARAMS[e]["run"] in ("O1", "O2")],
              "O3": [e for e in events if PARAMS[e]["run"].startswith("O3")]}
    res = {"n_null": N_NULL, "n_det": len(det), "events": events, "median_Mtot": float(np.median(Mt)),
           "median_chi_eff": float(np.median(chi)), "groups": {k: len(v) for k, v in groups.items()}, "stacks": {}}
    arrays = {}
    S = {}
    for g in ("1", "2"):
        for gname, sel in groups.items():
            on, null, cnt = stack(det, set(sel), g, nidx)
            st = zstats(on, null)
            S[(g, gname)] = (on, null)
            key = f"s{g}_{gname}"
            res["stacks"][key] = {k: v for k, v in st.items() if k in ("zmax", "p_global", "zmin", "p_global_deficit",
                                                                         "zmax_null_q")}
            arr_z = st["z"]
            i, j = np.unravel_index(np.nanargmax(arr_z), arr_z.shape)
            res["stacks"][key]["argmax_cell"] = [int(i), int(j)]
            res["stacks"][key]["on_at_max"] = float(on[i, j])
            res["stacks"][key]["min_p_cell"] = float(np.nanmin(st["p_cell"]))
            arrays[f"{key}_on"], arrays[f"{key}_mu"], arrays[f"{key}_sd"] = on, st["mu"], st["sd"]
            arrays[f"{key}_z"], arrays[f"{key}_pcell"], arrays[f"{key}_cnt"] = arr_z, st["p_cell"], cnt
            arrays[f"{key}_zmaxnull"] = st["zmax_null"]
            print(key, f"zmax {st['zmax']:.2f} p {st['p_global']:.3f}  zmin {st['zmin']:.2f} p_def "
                  f"{st['p_global_deficit']:.3f}  null zmax q50/99 {st['zmax_null_q'][0]:.2f}/{st['zmax_null_q'][2]:.2f}",
                  flush=True)
        for a, b in (("heavy", "light"), ("chi_high", "chi_low"), ("O1O2", "O3")):
            (oa, na), (ob, nb_) = S[(g, a)], S[(g, b)]
            st = zstats(oa - ob, na - nb_, two_sided=True)
            key = f"s{g}_{a}-{b}"
            res["stacks"][key] = {k: v for k, v in st.items() if k in ("zmax", "p_global", "zmax_null_q")}
            arrays[f"{key}_z"] = st["z"]
            print(key, f"|z|max {st['zmax']:.2f} p {st['p_global']:.3f}", flush=True)

    # expected fit deficit near the merger (relative, per cell), stack mean over detector-events
    for g in ("1", "2"):
        tp = np.nanmean([d[f"tpl{g}"] for d in det], axis=0)
        arrays[f"tpl{g}"] = tp
        for m in M_FIT:
            arrays[f"deficit{g}_m{m}"] = m * tp
        on, null = S[(g, "all")]
        mu, sd = arrays[f"s{g}_all_mu"], arrays[f"s{g}_all_sd"]
        top = np.argsort(tp.ravel())[::-1][:5]
        res[f"deficit{g}"] = [{"cell": [int(c) for c in np.unravel_index(k, tp.shape)],
                               "expected_m1": float(tp.ravel()[k]), "expected_m8": float(8 * tp.ravel()[k]),
                               "on_minus_null": float((on - mu).ravel()[k]), "null_sd": float(sd.ravel()[k])}
                              for k in top]
        w = tp / np.nansum(tp)                    # template-weighted cell average: the matched deficit statistic
        ok = np.isfinite(w) & np.isfinite(on)
        stat_on = float(np.sum(w[ok] * on[ok]))
        stat_nu = np.array([np.sum(w[ok] * x[ok]) for x in null])
        res[f"tplweighted{g}"] = {"on": stat_on, "null_mean": float(stat_nu.mean()), "null_sd": float(stat_nu.std()),
                                  "z": float((stat_on - stat_nu.mean()) / stat_nu.std()),
                                  "expected_shift_m1": float(-np.sum(w[ok] * tp[ok])),
                                  "expected_shift_m8": float(-8 * np.sum(w[ok] * tp[ok])),
                                  "expected_shift_m15": float(-15 * np.sum(w[ok] * tp[ok])),
                                  "p_excess": float((1 + np.sum(stat_nu >= stat_on)) / (1 + len(stat_nu)))}
        print("template-weighted", g, res[f"tplweighted{g}"], flush=True)

    # sanity: rho = 0 local recomputation reproduces the on-source cells
    d0 = det[0]
    for g in ("1", "2"):
        c = inject_cells(d0, g, "ringdown", 0)
        res[f"local_check{g}"] = float(np.nanmax(np.abs(c - d0[f"cells{g}"][0]) / np.abs(d0[f"cells{g}"][0])))
    print("local check", res["local_check1"], res["local_check2"], flush=True)

    # injections at the merger, every detector-event, per-detector whitened SNR rho
    res["injections"] = {}
    for kind in ("ringdown", "burst"):
        for g in ("1", "2"):
            on0, null = S[(g, "all")]
            mu, sd = arrays[f"s{g}_all_mu"], arrays[f"s{g}_all_sd"]
            zmax_nu = arrays[f"s{g}_all_zmaxnull"]
            rows = []
            for rho in RHO:
                cs = [inject_cells(d, g, kind, rho) for d in det]
                on = np.nanmean(cs, axis=0)
                with np.errstate(invalid="ignore"):
                    z = (on - mu) / sd
                zm = float(np.nanmax(z))
                rows.append({"rho": rho, "zmax": zm, "p_global": float((1 + np.sum(zmax_nu >= zm)) / (1 + N_NULL))})
                if rho == 5:
                    arrays[f"inj_{kind}_s{g}_z5"] = z
            res["injections"][f"{kind}_s{g}"] = rows
            print(kind, g, [(r["rho"], round(r["zmax"], 1), r["p_global"]) for r in rows], flush=True)

    res["variant"] = VARIANT
    json.dump(res, open(OUT / f"results_{VARIANT}.json", "w"), indent=1)
    np.savez_compressed(OUT / f"results_{VARIANT}.npz", T1=lib.T1, F1=lib.F1, T2=lib.T2, F2=lib.F2, **arrays)


if __name__ == "__main__":
    main()
