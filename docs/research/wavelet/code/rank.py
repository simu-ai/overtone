"""Secondary, not pre-registered (fixed null, 2026-12-28): a rank-based variant of the stacked tests, robust to single
loud detector-events. Per event and cell, each of its 301 reference times (on-source + 300 fakes) gets the normal score
of its rank among the event's 301 values of the family statistic (from stack.py's per-event row, detectors combined;
Vn and C without stack.py's >= 10 count floor, which is meant for the stack); NaN values score 0. The stack is the sum
of scores over events / sqrt(events with the cell), standardised by the null; the null draws, max-z, p and global p
are those of stack.py (same seed and draws). One event moves a cell by at most ~2.7 / sqrt(113) sigma.
--sens: the injections (inject.py) scored the same way, the injected row ranked among the event's other 300 rows.

uv run python docs/research/wavelet/code/rank.py [--sens]  ->  ../results_rank.json / .npz, ../sensitivity_rank.json"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from scipy.special import ndtri  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import lib  # noqa: E402
import stack  # noqa: E402

N = stack.NNULL


def event_stats(rows):
    """Family statistics of single-event rows (..., D)."""
    rows = np.asarray(rows, dtype=np.float64)
    sp = stack.split(rows)
    s = lib.stack_stats(**sp)
    with np.errstate(invalid="ignore", divide="ignore"):
        s["Vn"] = np.where(sp["vcnt"] > 0, sp["vsum"] / sp["vcnt"], np.nan)
        s["C"] = np.where(sp["ccnt"] > 0, sp["csum"] / sp["ccnt"], np.nan)
    return s


def scores(S):
    """(301, NW, ncell) normal scores of an event's statistics S (NaN -> 0), and the usable-cell mask."""
    fin = np.isfinite(S)
    rk = rankdata(np.where(fin, S, -np.inf), axis=0)
    sc = np.where(fin, ndtri((rk - 0.5) / S.shape[0]), 0.0)
    return sc.astype(np.float32), fin.mean(0) > 0.99


def score_against(v, others):
    """Normal score of values v (m, ...) ranked within others (300, ...) plus itself (mid-rank for ties)."""
    out = np.zeros(v.shape, np.float32)
    n = others.shape[0] + 1
    for i in range(v.shape[0]):
        lt = (others < v[i][None]).sum(0)
        eq = (others == v[i][None]).sum(0)
        out[i] = np.where(np.isfinite(v[i]), ndtri((lt + 0.5 * eq + 0.5) / n), 0.0)
    return out


def main_null():
    names = sorted(stack.PRM)
    rng = np.random.default_rng(stack.SEED)                     # the draws of stack.run
    idx = np.stack([rng.integers(1, 301, N) for _ in names], 1)
    on, cnt, null = {}, {}, {}
    for e, n in enumerate(names):
        S = event_stats(stack.event_rows(n))
        for f in lib.FAMILIES:
            sc, ok = scores(S[f])
            on[f] = on.get(f, 0) + sc[0]
            cnt[f] = cnt.get(f, 0) + ok
            null[f] = null[f] + sc[idx[:, e]] if f in null else sc[idx[:, e]].copy()
        if e % 20 == 0:
            print("rank", e, n, flush=True)
    res, gmin, npz = {"events": len(names), "tag": "rank", "tests": {}}, {}, {}
    for f in lib.FAMILIES:
        c = np.sqrt(np.maximum(cnt[f], 1))
        on_f, null_f = on[f] / c, null[f] / c
        mu, sd = null_f.mean(0), null_f.std(0)
        ok = (cnt[f] >= 50) & (sd > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            zon = np.where(ok, (on_f - mu) / sd, np.nan)
            znull = np.where(ok[None], (null_f - mu) / sd, np.nan)
        npz[f"{f}_mu"], npz[f"{f}_sd"], npz[f"{f}_z"], npz[f"{f}_cnt"] = mu, sd, zon, cnt[f]
        for part, wl in (("post", lib.POSTW), ("mirror", lib.MIRW)):
            zo = zon[wl]
            mon = np.nanmax(zo)
            mnull = np.nanmax(znull[:, wl].reshape(N, -1), 1)
            npz[f"{f}_{part}_nullmax"] = mnull.astype(np.float32)
            p = float((np.sum(mnull >= mon) + 1) / (N + 1))
            w, cc = np.unravel_index(np.nanargmax(zo), zo.shape)
            cell = lib.BAND_LABEL[cc] if f != "Vn" else f"L{lib.NODE_L[cc]} node {lib.NODE_K[cc]}"
            res["tests"][f"{f}_{part}"] = {"max_z": float(mon), "p": p, "window": lib.WNAMES[wl[w]], "cell": cell,
                                           "null_max_z_median": float(np.nanmedian(mnull)),
                                           "min_z": float(np.nanmin(zo))}
            srt = np.sort(mnull)
            gmin[f"{f}_{part}"] = (p, 1 - np.searchsorted(srt, mnull, side="left") / N)
    for label, keys in (("global_p_post", [k for k in gmin if k.endswith("_post")]), ("global_p_all", list(gmin))):
        pon = min(gmin[k][0] for k in keys)
        pn = np.min([gmin[k][1] for k in keys], 0)
        res[label] = float((np.sum(pn <= pon) + 1) / (N + 1))
        res[label + "_min_test_p"] = pon
    (HERE.parent / "results_rank.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(HERE.parent / "results_rank.npz", **npz)
    print(json.dumps({k: v for k, v in res.items() if k != "tests"}, indent=1))
    for k, v in res["tests"].items():
        print(f"{k:10s} maxz {v['max_z']:6.2f} p {v['p']:.3f}  {v['window']:12s} {v['cell']}")


def main_sens():
    import inject
    import sens
    names, real = inject.realisations()
    R = np.load(HERE.parent / "results_rank.npz")
    parts = sens.post_offsets()
    nset = real.shape[0]
    acc = {f: np.zeros((len(inject.TYPES), inject.NA, nset, len(lib.POSTW)) + R[f"{f}_mu"].shape[1:], np.float64)
           for f in lib.FAMILIES}
    for e, n in enumerate(names):
        rows = np.asarray(stack.event_rows(n), np.float64)
        S = event_stats(rows)
        inj = np.load(stack.SCR / "inj" / f"{n}.npy")
        for s in range(nset):
            k = real[s, e]
            b = np.repeat(rows[k][None], len(inject.TYPES) * inject.NA, 0)
            v = inj[s].reshape(-1, inj.shape[-1]).astype(np.float64)
            for sl, idx in parts:
                b[:, idx] = v[:, sl]
            Si = event_stats(b)
            keep = np.ones(rows.shape[0], bool)
            keep[k] = False
            for f in lib.FAMILIES:
                sc = score_against(Si[f][:, lib.POSTW], S[f][keep][:, lib.POSTW])
                acc[f][:, :, s] += sc.reshape((len(inject.TYPES), inject.NA) + sc.shape[1:])
        if e % 20 == 0:
            print("sens", e, n, flush=True)
    res, summ = {}, {}
    for ti, typ in enumerate(inject.TYPES):
        res[typ], summ[typ] = {}, {}
        for f in lib.FAMILIES:
            c = np.sqrt(np.maximum(R[f"{f}_cnt"][lib.POSTW], 1))
            with np.errstate(invalid="ignore", divide="ignore"):
                z = (acc[f][ti] / c - R[f"{f}_mu"][lib.POSTW]) / R[f"{f}_sd"][lib.POSTW]
            z = np.where(np.isfinite(R[f"{f}_z"][lib.POSTW]), z, np.nan)
            mz = np.nanmax(z.reshape(inject.NA, nset, -1), -1)
            nm = R[f"{f}_post_nullmax"]
            p = (np.sum(nm[None, None, :] >= mz[..., None], -1) + 1) / (len(nm) + 1)
            fr = [(a, float(np.mean(p[ai, 1:] < 0.01)), float(p[ai, 0])) for ai, a in enumerate(inject.AMPS[typ])]
            res[typ][f] = fr
            summ[typ][f] = {"a50": next((a for a, x, _ in fr if x >= 0.5), None),
                            "a90": next((a for a, x, _ in fr if x >= 0.9), None),
                            "on_source": next((a for a, _, pp in fr if pp < 0.01), None)}
    (HERE.parent / "sensitivity_rank.json").write_text(json.dumps({"summary": summ, "detail": res}, indent=1))
    for typ, d in summ.items():
        print(typ, d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sens", action="store_true")
    a = ap.parse_args()
    main_sens() if a.sens else main_null()
