"""Pre-registered subset and trend tests of post- vs pre-merger statistics (docs/research/subsets/prereg.json).

Reads 1/8 s bins (prep_raw.py for the raw path, or the prepost bins of the pipeline residuals), builds per
detector-event the on-source and fake-merger window statistics (prepost stat.DetEvent) at T = 1 ... 60 s, draws
10000 null stacks (one u per event, shared by its detectors and across scales), and computes:
  (i)  per subset x family (L, K, LxL): max |z| over the 63 band x scale cells, p from the subset's own null;
  (ii) per family (L, K) x parameter: max |Spearman rho| over cells between the per-event value and the parameter;
  one global p = calibrated min-p over all tests; sensitivity of a typical subset (a tercile).

uv run python docs/research/subsets/code/subsets.py raw|pipeline   ->  docs/research/subsets/results_<which>.{json,npz}"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("ppstat", HERE.parents[1] / "prepost" / "code" / "stat.py")
ppstat = importlib.util.module_from_spec(_spec)        # prepost/code/stat.py (DetEvent); "stat" is a stdlib name
_spec.loader.exec_module(ppstat)

BINS = {"raw": Path("/private/tmp/claude-501/s/888114121113/scratchpad/batch2/bins_raw"),
        "pipeline": Path("/private/tmp/claude-501/s/888114121113/scratchpad/prepost/bins")}
SCALES = np.array([1, 2, 4, 8, 16, 32, 60], dtype=float)
STEP, CLEAR = 1.0, 1.0
N_NULL, SEED = 10000, 7
PARAMS = json.loads((OUT / "params.json").read_text())
CONT = ("total_mass_source", "chirp_mass_source", "mass_ratio", "chi_eff", "final_spin", "f220", "snr")
RUNS = {"O1O2": ("O1", "O2"), "O3a": ("O3a",), "O3b": ("O3b",), "O4a": ("O4a",)}
NB = 9
ppstat.CLEAR = CLEAR


def load(which, events=None):
    dets = []
    files = sorted(BINS[which].glob("*.npz"), key=lambda p: PARAMS[p.stem]["gps"])
    for p in files:
        if p.stem not in PARAMS or (events is not None and p.stem not in events):
            continue
        d = np.load(p)
        for ifo in d["ifos"]:
            dets.append((p.stem, str(ifo), ppstat.DetEvent(d, str(ifo))))
    return dets


def build(dets):
    """on[k]: (scale, det, band); fake[k][s][j]: (n_tau, band) float32; ntau[(j, s)]."""
    nd = len(dets)
    on = {k: np.full((len(SCALES), nd, NB), np.nan) for k in ("L", "K")}
    fake = {k: [[None] * nd for _ in SCALES] for k in ("L", "K")}
    for j, (e, ifo, D) in enumerate(dets):
        grid = np.arange(np.ceil(D.lo / STEP) * STEP, D.hi, STEP)
        for s, T in enumerate(SCALES):
            if D.valid(np.array([0.0]), T, real=True)[0]:
                L, K, _, _ = D.stats(np.array([0.0]), T)
                on["L"][s, j], on["K"][s, j] = L[0], K[0]
            tau = grid[D.valid(grid, T)]
            L, K, _, _ = D.stats(tau, T)
            fake["L"][s][j], fake["K"][s][j] = L.astype(np.float32), K.astype(np.float32)
    return on, fake


def draws(dets, fake, events, n=N_NULL, seed=SEED):
    """G[k]: (scale, det, n, band) float32, the fake value of each null draw (NaN where unusable)."""
    rng = np.random.default_rng(seed)
    u = rng.random((n, len(events)))
    ev = {e: i for i, e in enumerate(events)}
    G = {k: np.full((len(SCALES), len(dets), n, NB), np.nan, dtype=np.float32) for k in fake}
    for j, (e, _, _) in enumerate(dets):
        for s in range(len(SCALES)):
            m = len(fake["L"][s][j])
            if m:
                ix = np.minimum((u[:, ev[e]] * m).astype(np.int64), m - 1)
                for k in fake:
                    G[k][s, j] = fake[k][s][j][ix]
    return G


def usable(on):
    return np.all(np.isfinite(on["L"]), axis=2) & np.all(np.isfinite(on["K"]), axis=2)     # (scale, det)


def stack(on, G, use, sel):
    """Stacked on (scale, band) and null (n, scale, band) for families L, K over dets sel & use."""
    out = {}
    for k in ("L", "K"):
        o = np.full((len(SCALES), NB), np.nan)
        nl = np.full((G[k].shape[2], len(SCALES), NB), np.nan, dtype=np.float32)
        for s in range(len(SCALES)):
            js = np.flatnonzero(sel & use[s])
            if len(js) < 3:
                continue
            o[s] = on[k][s, js].mean(0)
            with np.errstate(invalid="ignore"):
                nl[:, s] = np.nanmean(G[k][s, js], 0)
        out[k] = (o, nl)
    return out


def stack_pairs(on, G, use, sel, pairs):
    o = np.full((len(SCALES), NB), np.nan)
    nl = np.full((G["L"].shape[2], len(SCALES), NB), np.nan, dtype=np.float32)
    for s in range(len(SCALES)):
        ps = [(a, b) for a, b in pairs if sel[a] and sel[b] and use[s, a] and use[s, b]]
        if len(ps) < 3:
            continue
        a, b = np.array(ps).T
        o[s] = (on["L"][s, a] * on["L"][s, b]).mean(0)
        with np.errstate(invalid="ignore"):
            nl[:, s] = np.nanmean(G["L"][s, a] * G["L"][s, b], 0)
    return o, nl


def maxz(o, nl):
    mu, sd = np.nanmean(nl, 0), np.nanstd(nl, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z, zn = (o - mu) / sd, (nl - mu) / sd
    zmax = float(np.nanmax(np.abs(z)))
    nmax = np.nanmax(np.abs(zn.reshape(len(zn), -1)), 1)
    cell = np.unravel_index(np.nanargmax(np.abs(z)), z.shape)
    return zmax, nmax, z, (int(cell[0]), int(cell[1])), mu, sd


def spearman_max(v_on, v_null, x):
    """v_on (scale, ev, band), v_null (n, scale, ev, band) per-event values; x (ev,). max |rho| over cells for the
    on-source and each null draw; NaN events dropped per scale (on-source), NaN null values set to the event's null
    median."""
    n = v_null.shape[0]
    best_on, best_null, cell, rho_on = 0.0, np.zeros(n), None, np.full((len(SCALES), NB), np.nan)
    for s in range(len(SCALES)):
        ok = np.all(np.isfinite(v_on[s]), 1)
        if ok.sum() < 8:
            continue
        rx = np.argsort(np.argsort(x[ok])).astype(np.float64)
        rx = (rx - rx.mean()) / rx.std()
        a = v_on[s][ok]
        ra = np.argsort(np.argsort(a, 0), 0).astype(np.float64)
        ra = (ra - ra.mean(0)) / ra.std(0)
        r = (rx[:, None] * ra).mean(0)
        rho_on[s] = r
        b = v_null[:, s][:, ok].astype(np.float64)                 # (n, ev, band)
        med = np.nanmedian(b, 0)
        b = np.where(np.isfinite(b), b, med[None])
        for c0 in range(0, n, 2000):
            bb = b[c0:c0 + 2000]
            rb = np.argsort(np.argsort(bb, 1), 1).astype(np.float64)
            rb = (rb - rb.mean(1, keepdims=True)) / rb.std(1, keepdims=True)
            rn = np.abs(np.einsum("e,neb->nb", rx, rb) / len(rx)).max(1)
            best_null[c0:c0 + 2000] = np.maximum(best_null[c0:c0 + 2000], rn)
        if np.abs(r).max() > best_on:
            best_on, cell = float(np.abs(r).max()), (s, int(np.argmax(np.abs(r))))
    return best_on, best_null, cell, rho_on


def per_event(on, G, use, dets, events):
    """Per-event mean over its usable detectors: on (scale, ev, band), null (n, scale, ev, band)."""
    ix = {e: i for i, e in enumerate(events)}
    n = G["L"].shape[2]
    vo = {k: np.full((len(SCALES), len(events), NB), np.nan) for k in ("L", "K")}
    vn = {k: np.full((n, len(SCALES), len(events), NB), np.nan, dtype=np.float32) for k in ("L", "K")}
    for s in range(len(SCALES)):
        for e in events:
            js = [j for j, d in enumerate(dets) if d[0] == e and use[s, j]]
            if not js:
                continue
            for k in ("L", "K"):
                vo[k][s, ix[e]] = on[k][s, js].mean(0)
                with np.errstate(invalid="ignore"):
                    vn[k][:, s, ix[e]] = np.nanmean(G[k][s, js], 0)
    return vo, vn


def subsets(events, bounds):
    S = {"all": set(events)}
    for p in CONT:
        lo, hi = bounds[p]
        v = {e: PARAMS[e][p] for e in events}
        S[f"{p}:low"] = {e for e in events if v[e] <= lo}
        S[f"{p}:mid"] = {e for e in events if lo < v[e] <= hi}
        S[f"{p}:high"] = {e for e in events if v[e] > hi}
    for r, rs in RUNS.items():
        S[f"run:{r}"] = {e for e in events if PARAMS[e]["run"] in rs}
    return S


def pval(stat_on, null):
    return float((1 + np.sum(null >= stat_on)) / (1 + len(null)))


def null_pvals(null):
    """p of each null draw within its own null distribution (rank based)."""
    order = np.argsort(-null, kind="stable")
    ranks = np.empty(len(null))
    ranks[order] = np.arange(1, len(null) + 1)
    return ranks / (1 + len(null))


def main(which, bounds_from=None):
    t0 = time.time()
    events_all = None
    dets = load(which)
    events = sorted({d[0] for d in dets}, key=lambda e: PARAMS[e]["gps"])
    if bounds_from is None:
        ref = events
    else:
        ref = json.loads(Path(bounds_from).read_text())["events"]
    bounds = {p: [float(np.quantile([PARAMS[e][p] for e in ref], q)) for q in (1 / 3, 2 / 3)] for p in CONT}
    on, fake = build(dets)
    G = draws(dets, fake, events)
    use = usable(on)
    print(f"{which}: {len(events)} events, {len(dets)} dets, usable per scale {use.sum(1).tolist()}, "
          f"{time.time() - t0:.0f} s", flush=True)
    S = subsets(events, bounds)
    pairs = []
    for e in events:
        js = [j for j, d in enumerate(dets) if d[0] == e]
        if len(js) == 2:
            pairs.append(tuple(js))
    R = {"which": which, "events": events, "n_dets": len(dets), "bounds": bounds, "scales": SCALES.tolist(),
         "bands": ["full"] + [f"{a:.0f}-{b:.0f}" for a, b in zip(np.geomspace(20, 2000, 9)[:-1],
                                                                  np.geomspace(20, 2000, 9)[1:])],
         "tests": {}}
    arrays = {}
    nulls = {}
    for name, evs in S.items():
        sel = np.array([d[0] in evs for d in dets])
        st = stack(on, G, use, sel)
        st["LxL"] = stack_pairs(on, G, use, sel, pairs)
        for k, (o, nl) in st.items():
            if not np.isfinite(o).any():
                continue
            zmax, nmax, z, cell, mu, sd = maxz(o, nl)
            key = f"subset|{name}|{k}"
            R["tests"][key] = {"n_events": len(evs), "n_dets": int(sel.sum()), "stat": zmax, "p": pval(zmax, nmax),
                               "cell": [SCALES[cell[0]], R["bands"][cell[1]]], "z_cell": float(z[cell]),
                               "on_cell": float(o[cell]), "mu_cell": float(mu[cell]), "sd_cell": float(sd[cell])}
            nulls[key] = nmax
            arrays[f"{key}|z"] = z
            arrays[f"{key}|sd"] = sd
            arrays[f"{key}|on"] = o
        print(name, len(evs), {k: round(R["tests"][f"subset|{name}|{k}"]["p"], 3) for k in st
                               if f"subset|{name}|{k}" in R["tests"]}, flush=True)
    vo, vn = per_event(on, G, use, dets, events)
    for p in CONT:
        x = np.array([PARAMS[e][p] for e in events])
        for k in ("L", "K"):
            best, bnull, cell, rho = spearman_max(vo[k], vn[k], x)
            key = f"trend|{p}|{k}"
            R["tests"][key] = {"stat": best, "p": pval(best, bnull), "cell": [SCALES[cell[0]], R["bands"][cell[1]]],
                               "rho_cell": float(rho[cell])}
            nulls[key] = bnull
            arrays[f"{key}|rho"] = rho
        print("trend", p, {k: round(R["tests"][f"trend|{p}|{k}"]["p"], 3) for k in ("L", "K")}, flush=True)
    keys = list(R["tests"])
    P = np.array([null_pvals(nulls[k]) for k in keys])           # (tests, n)
    pmin_null = P.min(0)
    pmin = min(R["tests"][k]["p"] for k in keys)
    R["global"] = {"n_tests": len(keys), "min_p": pmin, "p_global": pval(-pmin, -pmin_null),
                   "best": sorted(((R["tests"][k]["p"], k) for k in keys))[:8],
                   "min_p_null_q": np.quantile(pmin_null, [0.01, 0.05, 0.5]).tolist()}
    print("GLOBAL", R["global"], flush=True)
    srt = np.sort(P, 0)
    arrays["null_sorted_p_q"] = np.quantile(srt, [0.05, 0.5, 0.95], axis=1)
    arrays["test_keys"] = np.array(keys)
    arrays["test_p"] = np.array([R["tests"][k]["p"] for k in keys])
    R["sensitivity"] = sensitivity(on, G, use, dets, S, nulls, pmin_null)
    R["null_sd_all_L"] = arrays["subset|all|L|sd"].tolist()
    json.dump(R, open(OUT / f"results_{which}.json", "w"), indent=1, default=float)
    np.savez_compressed(OUT / f"results_{which}.npz", **{k.replace("|", "__"): v for k, v in arrays.items()},
                        on_L=on["L"], on_K=on["K"], use=use, dets=np.array([f"{e}|{i}" for e, i, _ in dets]),
                        G_L_sd=np.nanstd(G["L"], 2), G_L_mu=np.nanmean(G["L"], 2))
    print(f"done {time.time() - t0:.0f} s")


def sensitivity(on, G, use, dets, S, nulls, pmin_null, xs=np.geomspace(0.003, 3.0, 49)):
    """Post-merger power excess x over [p1, p1 + T_inj) in every detector-event of a typical subset (the
    total_mass_source mid tercile, and 'all'): the stacked L shifts by log1p(x c), c = min(T_inj, T)/T, in every
    band (broadband) or in one band (+ its share in the full band). x50 / x90: detected in 50 / 90 % of null draws
    at local p < 0.01 (the subset's own max-|z| null) and at global p < 0.01 (the local threshold the trials
    factor over all tests implies)."""
    p_glob_thr = float(np.quantile(pmin_null, 0.01))           # a test p below this gives global p < 0.01
    out = {"p_local_for_global_0.01": p_glob_thr, "rows": []}
    for name in ("total_mass_source:mid", "all"):
        sel = np.array([d[0] in S[name] for d in dets])
        o, nl = stack(on, G, use, sel)["L"]
        mu, sd = np.nanmean(nl, 0), np.nanstd(nl, 0)
        zn = (nl - mu) / sd
        nmax = np.nanmax(np.abs(zn.reshape(len(zn), -1)), 1)
        thr = {"local": float(np.quantile(nmax, 0.99)), "global": float(np.quantile(nmax, 1 - p_glob_thr))}
        share = np.nanmean(np.array([[D.C2[b, -1] / D.C2[0, -1] for b in range(NB)] for _, _, D in dets]), 0)
        zs = zn[:2000]
        for kind in ["broadband"] + [f"band{b}" for b in range(1, NB)]:
            for Tinj in SCALES:
                row = {"subset": name, "n_events": len(S[name]), "kind": kind, "T_inj": float(Tinj)}
                for lvl, th in thr.items():
                    for q, lab in ((0.5, "x50"), (0.9, "x90")):
                        row[f"{lab}_{lvl}"] = None
                    for x in xs:
                        c = np.minimum(Tinj, SCALES) / SCALES
                        d = np.zeros((len(SCALES), NB))
                        if kind == "broadband":
                            d[:] = np.log1p(x * c)[:, None]
                        else:
                            b = int(kind[4:])
                            d[:, b] = np.log1p(x * c)
                            d[:, 0] = np.log1p(x * c * share[b])
                        det = np.mean(np.nanmax(np.abs(zs + d / sd).reshape(len(zs), -1), 1) >= th)
                        for q, lab in ((0.5, "x50"), (0.9, "x90")):
                            if row[f"{lab}_{lvl}"] is None and det >= q:
                                row[f"{lab}_{lvl}"] = float(x)
                        if row[f"x90_{lvl}"] is not None:
                            break
                out["rows"].append(row)
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
