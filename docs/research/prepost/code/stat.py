"""Post- vs pre-merger statistics of the residual, stacked over the 39 events, with an off-source fake-merger null.

For a reference time tau (s from the event GPS; tau = 0 is the merger) and scale T:
  pre  = [tau + p0 - T, tau + p0),   post = [tau + p1, tau + p1 + T),   (p0, p1) = the run's protected window.
Per detector-event and (band, T), from the binned sums of prep.py (good samples only):
  power    L = log(P_post / P_pre),  P = sum y^2 / n
  kurtosis K = k_post - k_pre,       k = n sum y^4 / (sum y^2)^2 - 3
  glitch   G = (n_flags_post - n_flags_pre) / T   (transient-mask flags whose start lies in the window)
A window needs >= 50 % good samples. Stack = equal-weight mean over detector-events (both detectors); for power
also the coincident product L_H1 * L_L1 averaged over events with both detectors.

Null: fake merger times tau on a 0.5 s grid (common to H1 and L1), whose windows fit inside the span and stay >= 1 s
clear of the real protected window. A null stack draws one fake per event independently (uniform u per event; at
each scale the fake is the u-quantile of that scale's valid list, so the draws are matched across scales). Per
cell z = (on - null mean) / null sd; global statistic max |z| over the cells of a family; global p = fraction of
null stacks with a larger max.

uv run python docs/research/prepost/code/stat.py   ->  docs/research/prepost/results.{json,npz}"""
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
BINS = Path(os.environ.get("PREPOST_SCR", "/private/tmp/claude-501/s/888114121113/scratchpad/prepost/bins"))
PARAMS = json.loads((OUT.parent / "stacks" / "params.json").read_text())
SCALES = np.array([1, 4, 16, 64, 256, 512], dtype=float)
STEP = 0.5
CLEAR = 1.0
MINGOOD = 0.5
N_NULL = 20000
SEED = 7


class DetEvent:
    """Window statistics of one detector-event at the merger (row 0) and at its fakes, per scale."""

    def __init__(self, d, ifo):
        self.dt, self.k0 = float(d["dt"]), int(d["k0"])
        self.p0, self.p1 = (float(v) for v in d["protect"])
        n = d[f"{ifo}_n"].astype(np.float64)
        self.nb = len(n)
        self.fs = float(d[f"{ifo}_fs"])
        self.Cn = np.r_[0, np.cumsum(n)]
        self.S2 = d[f"{ifo}_S2"]
        self.C2 = np.c_[np.zeros(len(self.S2)), np.cumsum(self.S2, 1)]
        self.C4 = np.c_[np.zeros(len(self.S2)), np.cumsum(d[f"{ifo}_S4"], 1)]
        fl = d[f"{ifo}_flags"]
        self.flag_t = np.sort(fl[:, 0]) if len(fl) else np.zeros(0)
        self.lo = self.k0 * self.dt
        self.hi = (self.k0 + self.nb) * self.dt

    def edges(self, tau, T):
        """Bin index ranges of the pre and post windows for reference times tau (array)."""
        a1 = np.floor((tau + self.p0) / self.dt).astype(np.int64) - self.k0
        a0 = a1 - int(round(T / self.dt))
        b0 = np.ceil((tau + self.p1) / self.dt).astype(np.int64) - self.k0
        b1 = b0 + int(round(T / self.dt))
        return a0, a1, b0, b1

    def window(self, i0, i1):
        """Power and excess kurtosis per band of bins [i0, i1) (NaN if < MINGOOD good samples)."""
        n = self.Cn[i1] - self.Cn[i0]
        s2 = self.C2[:, i1] - self.C2[:, i0]
        s4 = self.C4[:, i1] - self.C4[:, i0]
        good = n / ((i1 - i0) * self.dt * self.fs)
        with np.errstate(invalid="ignore", divide="ignore"):
            P = s2 / n
            K = n * s4 / s2 ** 2 - 3
        bad = good < MINGOOD
        P[:, bad] = np.nan
        K[:, bad] = np.nan
        return P, K

    def stats(self, tau, T):
        a0, a1, b0, b1 = self.edges(tau, T)
        Pa, Ka = self.window(a0, a1)
        Pb, Kb = self.window(b0, b1)
        L = np.log(Pb / Pa).T                         # (n_tau, bands)
        K = (Kb - Ka).T
        t_pre0, t_pre1 = (a0 + self.k0) * self.dt, (a1 + self.k0) * self.dt
        t_post0, t_post1 = (b0 + self.k0) * self.dt, (b1 + self.k0) * self.dt
        c = lambda u, v: np.searchsorted(self.flag_t, v) - np.searchsorted(self.flag_t, u)
        G = (c(t_post0, t_post1) - c(t_pre0, t_pre1)) / T
        n = (self.Cn[a1] - self.Cn[a0]) + (self.Cn[b1] - self.Cn[b0])
        s2 = (self.C2[:, a1] - self.C2[:, a0]) + (self.C2[:, b1] - self.C2[:, b0])
        with np.errstate(invalid="ignore", divide="ignore"):
            S = np.log(s2 / n / (self.C2[:, -1:] / self.Cn[-1])).T     # level of pre + post / whole-span mean
        S[~np.isfinite(L)] = np.nan
        return L, K, G, S

    def valid(self, tau, T, real=False):
        ok = (tau + self.p0 - T >= self.lo) & (tau + self.p1 + T <= self.hi)
        if not real:
            ok &= (tau + self.p1 + T < self.p0 - CLEAR) | (tau + self.p0 - T > self.p1 + CLEAR)
        return ok


def load():
    dets = []
    for p in sorted(BINS.glob("*.npz"), key=lambda p: PARAMS[p.stem]["gps"]):
        d = np.load(p)
        for ifo in d["ifos"]:
            dets.append((p.stem, str(ifo), DetEvent(d, str(ifo))))
    return dets


def build(dets):
    """On-source and fake statistics. Returns per scale: on (n_det, ...) and fakes list of arrays."""
    events = sorted({e for e, _, _ in dets}, key=lambda e: PARAMS[e]["gps"])
    res = {"events": events, "dets": [(e, i) for e, i, _ in dets], "scales": SCALES.tolist()}
    on = {k: np.full((len(SCALES), len(dets), *s), np.nan) for k, s in (("L", (9,)), ("K", (9,)), ("G", ()),
                                                                          ("S", (9,)))}
    fakes = {k: [[None] * len(dets) for _ in SCALES] for k in on}
    ntau = {}
    for j, (e, ifo, D) in enumerate(dets):
        grid = np.arange(np.ceil(D.lo / STEP) * STEP, D.hi, STEP)
        for s, T in enumerate(SCALES):
            if D.valid(np.array([0.0]), T, real=True)[0]:
                L, K, G, S = D.stats(np.array([0.0]), T)
                on["L"][s, j], on["K"][s, j], on["G"][s, j], on["S"][s, j] = L[0], K[0], G[0], S[0]
            tau = grid[D.valid(grid, T)]
            ntau[(e, s)] = len(tau)
            L, K, G, S = D.stats(tau, T)
            fakes["L"][s][j], fakes["K"][s][j], fakes["G"][s][j], fakes["S"][s][j] = L, K, G, S
    return res, on, fakes, ntau


def null_draws(dets, events, ntau, n=N_NULL, seed=SEED):
    """Indices into each det's fake list per scale, one u per event per draw (shared by its detectors)."""
    rng = np.random.default_rng(seed)
    u = rng.random((n, len(events)))
    ev_ix = {e: k for k, e in enumerate(events)}
    idx = np.zeros((len(SCALES), len(dets), n), dtype=np.int64)
    ok = np.zeros((len(SCALES), len(dets)), dtype=bool)
    for j, (e, _, _) in enumerate(dets):
        for s in range(len(SCALES)):
            m = ntau[(e, s)]
            if m:
                ok[s, j] = True
                idx[s, j] = np.minimum((u[:, ev_ix[e]] * m).astype(np.int64), m - 1)
    return idx, ok


def stacks(on, fakes, idx, ok, sel, dets):
    """Stack per family: on-source cells, null cells (N_NULL draws). sel: boolean over dets."""
    out = {}
    n = idx.shape[2]
    for k in ("L", "K", "G", "S"):
        shp = on[k].shape[2:]
        on_s = np.full((len(SCALES), *shp), np.nan)
        null = np.full((n, len(SCALES), *shp), np.nan)
        for s in range(len(SCALES)):
            use = [j for j in range(len(dets)) if sel[j] and ok[s, j] and np.all(np.isfinite(on[k][s, j]))]
            if len(use) < 3:
                continue
            on_s[s] = np.nanmean(on[k][s, use], 0)
            acc = np.zeros((n, *shp))
            cnt = np.zeros((n, *shp))
            for j in use:
                v = fakes[k][s][j][idx[s, j]]
                f = np.isfinite(v)
                acc += np.where(f, v, 0)
                cnt += f
            with np.errstate(invalid="ignore"):
                null[:, s] = acc / cnt
        out[k] = (on_s, null)
    # coincident H1 x L1 product of the power log ratio
    pairs = {}
    for j, (e, ifo, _) in enumerate(dets):
        if sel[j]:
            pairs.setdefault(e, []).append(j)
    pairs = [v for v in pairs.values() if len(v) == 2]
    on_s = np.full((len(SCALES), 9), np.nan)
    null = np.full((n, len(SCALES), 9), np.nan)
    for s in range(len(SCALES)):
        use = [(a, b) for a, b in pairs if ok[s, a] and np.all(np.isfinite(on["L"][s, a]))
               and np.all(np.isfinite(on["L"][s, b]))]
        if len(use) < 3:
            continue
        on_s[s] = np.mean([on["L"][s, a] * on["L"][s, b] for a, b in use], 0)
        acc = np.zeros((n, 9))
        cnt = np.zeros((n, 9))
        for a, b in use:
            v = fakes["L"][s][a][idx[s, a]] * fakes["L"][s][b][idx[s, b]]
            f = np.isfinite(v)
            acc += np.where(f, v, 0)
            cnt += f
        with np.errstate(invalid="ignore"):
            null[:, s] = acc / cnt
    out["LxL"] = (on_s, null)
    return out


def zscore(on_s, null):
    mu, sd = np.nanmean(null, 0), np.nanstd(null, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (on_s - mu) / sd
        zn = (null - mu) / sd
    return z, zn, mu, sd


def global_p(on_s, null):
    z, zn, mu, sd = zscore(on_s, null)
    flat = lambda a: a.reshape(a.shape[0], -1) if a.ndim > 1 else a
    zmax = np.nanmax(np.abs(z))
    nmax = np.nanmax(np.abs(flat(zn)), 1)
    zhi = np.nanmax(z)
    nhi = np.nanmax(flat(zn), 1)
    cell = np.unravel_index(np.nanargmax(np.abs(z)), z.shape)
    return {"zmax_abs": float(zmax), "p_global": float((1 + np.sum(nmax >= zmax)) / (1 + len(nmax))),
            "zmax_excess": float(zhi), "p_global_excess": float((1 + np.sum(nhi >= zhi)) / (1 + len(nhi))),
            "cell": [int(c) for c in cell], "null_max_q": np.nanquantile(nmax, [0.5, 0.95, 0.99]).tolist()}, z, nmax


def per_det_percentiles(on, fakes, dets):
    """Per detector-event, per cell: fraction of its own fakes below the on-source value (power family)."""
    q = np.full(on["L"].shape, np.nan)
    for s in range(len(SCALES)):
        for j in range(len(dets)):
            F = fakes["L"][s][j]
            if F is None or len(F) == 0 or not np.all(np.isfinite(on["L"][s, j])):
                continue
            with np.errstate(invalid="ignore"):
                q[s, j] = np.nanmean(F < on["L"][s, j], 0)
    return q


def main():
    dets = load()
    res, on, fakes, ntau = build(dets)
    events = res["events"]
    idx, ok = null_draws(dets, events, ntau)
    M = np.array([PARAMS[e]["total_mass"] for e in events])
    mmed = float(np.median(M))
    groups = {"all": lambda e: True,
              "heavy": lambda e: PARAMS[e]["total_mass"] > mmed, "light": lambda e: PARAMS[e]["total_mass"] <= mmed,
              "O1O2": lambda e: PARAMS[e]["run"] in ("O1", "O2"), "O3": lambda e: PARAMS[e]["run"].startswith("O3")}
    R = {"scales": SCALES.tolist(), "bands": ["full"] + [f"{a:.0f}-{b:.0f}" for a, b in
                                                          zip(np.geomspace(20, 2000, 9)[:-1],
                                                              np.geomspace(20, 2000, 9)[1:])],
         "mass_median": mmed, "n_det_per_scale": ok.sum(1).tolist(),
         "n_det_onsource_per_scale": np.isfinite(on["L"][:, :, 0]).sum(1).tolist(),
         "n_fakes_median_per_scale": [float(np.median([ntau[(e, s)] for e in events])) for s in range(len(SCALES))],
         "groups": {}}
    arrays = {}
    for g, f in groups.items():
        sel = np.array([f(e) for e, _, _ in dets])
        st = stacks(on, fakes, idx, ok, sel, dets)
        R["groups"][g] = {"n_det": int(sel.sum())}
        for k, (on_s, null) in st.items():
            gp, z, nmax = global_p(on_s, null)
            R["groups"][g][k] = gp
            arrays[f"{g}_{k}_on"] = on_s
            arrays[f"{g}_{k}_z"] = z
            arrays[f"{g}_{k}_mu"] = np.nanmean(null, 0)
            arrays[f"{g}_{k}_sd"] = np.nanstd(null, 0)
            if g == "all":
                arrays[f"{g}_{k}_nullmax"] = nmax.astype(np.float32)
                if k == "L":
                    arrays[f"{g}_{k}_null"] = null[:2000].astype(np.float32)
        print(g, {k: (round(v["zmax_abs"], 2), round(v["p_global"], 3), v["cell"])
                  for k, v in R["groups"][g].items() if k != "n_det"}, flush=True)
    q = per_det_percentiles(on, fakes, dets)
    arrays["det_q"] = q
    arrays["on_L"], arrays["on_K"], arrays["on_G"] = on["L"], on["K"], on["G"]
    # pooled per-detector-event percentiles: KS against uniform, per scale (full band and all bands)
    from scipy.stats import kstest
    R["det_percentile_ks"] = {}
    for s, T in enumerate(SCALES):
        v = q[s, :, 0]
        v = v[np.isfinite(v)]
        R["det_percentile_ks"][f"{T:g}"] = {"n": int(len(v)), "mean": float(v.mean()),
                                           "p_ks": float(kstest(v, "uniform").pvalue),
                                           "n_gt_0.95": int(np.sum(v > 0.95)), "n_lt_0.05": int(np.sum(v < 0.05))}
    # most extreme detector-event cells
    flat = [(min(q[s, j, b], 1 - q[s, j, b]), dets[j][0], dets[j][1], SCALES[s], R["bands"][b], float(on["L"][s, j, b]))
            for s in range(len(SCALES)) for j in range(len(dets)) for b in range(9) if np.isfinite(q[s, j, b])]
    flat.sort()
    R["det_extremes"] = [{"p_one_side": a, "event": e, "ifo": i, "T": T, "band": b, "log_ratio": l}
                         for a, e, i, T, b, l in flat[:12]]
    R["dets"] = [list(d) for d in res["dets"]]
    # sensitivity: post power x (1 + x) for T_inj s after p1 in every detector-event (all bands or one band);
    # added to the binned sum, i.e. extra Gaussian noise with x times the local band power
    R["sensitivity"] = sensitivity(dets, on, fakes, idx, ok, events)
    json.dump(R, open(OUT / "results.json", "w"), indent=1)
    np.savez_compressed(OUT / "results.npz", **arrays)


def sensitivity(dets, on, fakes, idx, ok, events, xs=np.geomspace(0.002, 2.0, 61)):
    """Fractional post-merger power excess x injected over [p1, p1 + T_inj) in every detector-event (all bands, or one
    band; the band's added power also enters the full band), added to the binned sums (= extra Gaussian noise of x
    times the local band power). Per (kind, T_inj):
      x_global_p01: smallest x for which the real on-source stack (+ injection) has global p < 0.01 (power family,
                    max |z| over band x scale);  x_cell_z3: smallest x with matched cell z >= 3 (on-source);
      x50, x90:     smallest x detected (global p < 0.01) in 50 % / 90 % of null realisations: the injection's
                    stack shift d(x) is added to 2000 null stacks in place of the one on-source noise realisation."""
    sel = np.ones(len(dets), dtype=bool)
    st = stacks(on, fakes, idx, ok, sel, dets)
    on0, null = st["L"]
    z0, zn, mu, sd = zscore(on0, null)
    nmax = np.nanmax(np.abs(zn.reshape(len(zn), -1)), 1)
    thr = float(np.quantile(nmax, 0.99))
    # power fractions (band in full band) for the full-band cell
    out = {"z_global_thr_p01": thr, "x_grid": xs.tolist(), "rows": []}
    usable = [(s, j) for s in range(len(SCALES)) for j in range(len(dets))
              if ok[s, j] and np.all(np.isfinite(on["L"][s, j]))]
    for kind in ["broadband"] + [f"band{b}" for b in range(1, 9)]:
        for si, Tinj in enumerate(SCALES):
            best = {"kind": kind, "T_inj": float(Tinj), "x_global_p01": None, "x_cell_z3": None, "x50": None,
                    "x90": None}
            for x in xs:
                on_x = np.full_like(on0, np.nan)
                for s, T in enumerate(SCALES):
                    vals = []
                    for (ss, j) in usable:
                        if ss != s:
                            continue
                        D = dets[j][2]
                        L = on["L"][s, j].copy()
                        a0, a1, b0, b1 = D.edges(np.array([0.0]), T)
                        # covered fraction of the post window's good samples
                        i_end = int(np.ceil((D.p1 + Tinj) / D.dt)) - D.k0
                        c1 = min(b1[0], i_end)
                        S2cov = D.C2[:, c1] - D.C2[:, b0[0]] if c1 > b0[0] else np.zeros(9)
                        S2post = D.C2[:, b1[0]] - D.C2[:, b0[0]]
                        add = np.zeros(9)
                        if kind == "broadband":
                            add[:] = x * S2cov
                        else:
                            b = int(kind[4:])
                            add[b] = x * S2cov[b]
                            add[0] = x * S2cov[b]          # the band's added power also enters the full band
                        L = L + np.log1p(add / S2post)
                        vals.append(L)
                    if len(vals) >= 3:
                        on_x[s] = np.mean(vals, 0)
                z = (on_x - mu) / sd
                zg = np.nanmax(np.abs(z))
                dz = (on_x - on0) / sd
                det = np.mean(np.nanmax(np.abs(zn[:2000] + dz).reshape(2000, -1), 1) >= thr)
                if best["x50"] is None and det >= 0.5:
                    best["x50"] = float(x)
                if best["x90"] is None and det >= 0.9:
                    best["x90"] = float(x)
                bcell = 0 if kind == "broadband" else int(kind[4:])
                if best["x_global_p01"] is None and zg >= thr:
                    best["x_global_p01"] = float(x)
                if best["x_cell_z3"] is None and z[si, bcell] >= 3:
                    best["x_cell_z3"] = float(x)
                if None not in (best["x_global_p01"], best["x_cell_z3"], best["x50"], best["x90"]):
                    break
            out["rows"].append(best)
            print(best, flush=True)
    return out


if __name__ == "__main__":
    main()
