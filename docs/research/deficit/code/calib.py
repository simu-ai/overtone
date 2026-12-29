"""Post-hoc (not pre-registered), 2026-12-29: two-sided calibration of the wavelet study's on-source DEFICITS.

For each family x {post, mirror} the on-source MIN z over cells is compared with the null distribution of the
per-stack min z (the 10 000 stacks of stack.py, same seed and draws), and the count of cells with z < -3 with the
null's distribution of that count; a global deficit p is the calibrated min-p over families (post 8, mirror 8, all 16).
Done for the pre-registered statistic (mean/sd z) and for the rank-based variant (rank.py).

Also a selection-matched null: fakes drawn only among those whose shifted protected window [t + p0, t + p1] holds no
transient-mask flag in either detector (the on-source has 4 of 113; the fakes 8 %), mimicking that real events come
from clean data (searches' vetoes, and our own exclusion of LVK glitch-subtracted events).

uv run python docs/research/deficit/code/calib.py  ->  ../calib.json, ../calib.npz"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WCODE = HERE.parents[1] / "wavelet" / "code"
sys.path.insert(0, str(WCODE))
import numpy as np  # noqa: E402

import lib  # noqa: E402
import rank  # noqa: E402
import stack  # noqa: E402

RAW = HERE.parents[3] / "data" / "raw"
OUT = HERE.parent
N = stack.NNULL
NAMES = sorted(stack.PRM)
GROUPS = {"post": lib.POSTW, "mirror": lib.MIRW}
SUBW = {"post0": list(range(5)), "post50": list(range(5, 10)), "mirror": lib.MIRW}


def eligible(name):
    """(300,) bool: fake k has no mask flag overlapping [t + p0, t + p1] in either detector."""
    p = stack.PRM[name]
    m = json.loads((RAW / f"{name}-raw_mask.json").read_text())
    a, b = p["protect"]
    t = np.array(p["fakes"])[:, None]
    ok = np.ones(len(p["fakes"]), bool)
    for ifo in ("H1", "L1"):
        s = np.array([(f["start"], f["end"]) for f in m[ifo]["flags"]]).reshape(-1, 2)
        if len(s):
            ok &= ~np.any((s[None, :, 1] >= t + a) & (s[None, :, 0] <= t + b), 1)
    return ok


def draws(matched):
    if not matched:
        rng = np.random.default_rng(stack.SEED)                    # the draws of stack.run
        return np.stack([rng.integers(1, 301, N) for _ in NAMES], 1)
    rng = np.random.default_rng(stack.SEED + 1)
    cols = []
    for n in NAMES:
        ok = np.flatnonzero(eligible(n)) + 1
        cols.append(ok[rng.integers(0, len(ok), N)])
    return np.stack(cols, 1)


def prereg_stats(rows, idx):
    on = stack.stats(np.sum([r[0].astype(np.float64) for r in rows], 0))
    null = {f: np.zeros((N,) + v.shape, np.float32) for f, v in on.items()}
    for c0 in range(0, N, stack.CHUNK):
        acc = np.zeros((stack.CHUNK, stack.D))
        for e, r in enumerate(rows):
            acc += r[idx[c0:c0 + stack.CHUNK, e]]
        s = stack.stats(acc)
        for f in null:
            null[f][c0:c0 + stack.CHUNK] = s[f]
    out = {}
    for f in lib.FAMILIES:
        mu, sd = np.nanmean(null[f], 0), np.nanstd(null[f], 0)
        ok = np.isfinite(on[f]) & (sd > 0) & (np.isfinite(null[f]).mean(0) > 0.99)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f] = (np.where(ok, (on[f] - mu) / sd, np.nan), np.where(ok[None], (null[f] - mu) / sd, np.nan))
    return out, on


def rank_stats(rows, idx):
    on, cnt, null = {}, {}, {}
    for e, r in enumerate(rows):
        S = rank.event_stats(r)
        for f in lib.FAMILIES:
            sc, ok = rank.scores(S[f])
            on[f] = on.get(f, 0) + sc[0]
            cnt[f] = cnt.get(f, 0) + ok
            null[f] = null[f] + sc[idx[:, e]] if f in null else sc[idx[:, e]].copy()
    out = {}
    for f in lib.FAMILIES:
        c = np.sqrt(np.maximum(cnt[f], 1))
        on_f, null_f = on[f] / c, null[f] / c
        mu, sd = null_f.mean(0), null_f.std(0)
        ok = (cnt[f] >= 50) & (sd > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f] = (np.where(ok, (on_f - mu) / sd, np.nan), np.where(ok[None], (null_f - mu) / sd, np.nan))
    return out


def pcal(on, null, lower=True):
    """calibrated one-sided p of a scalar on against null (N,): P(null <= on) if lower."""
    return float((np.sum(null <= on if lower else null >= on) + 1) / (len(null) + 1))


def calibrate(Z, arrs=None, tag=""):
    res, pn = {}, {}
    for f in lib.FAMILIES:
        zon, znull = Z[f]
        for part, wl in GROUPS.items():
            zo, zn = zon[wl], znull[:, wl].reshape(N, -1)
            mon, mnull = np.nanmin(zo), np.nanmin(zn, 1)
            Mon, Mnull = np.nanmax(zo), np.nanmax(zn, 1)
            con, cnull = int(np.sum(zo < -3)), np.sum(zn < -3, 1)
            Con, Cnull = int(np.sum(zo > 3)), np.sum(zn > 3, 1)
            w, c = np.unravel_index(np.nanargmin(zo), zo.shape)
            name = f"{f}_{part}"
            if arrs is not None:
                arrs[f"{tag}_{name}_nullmin"] = mnull.astype(np.float32)
                arrs[f"{tag}_{name}_nullcount"] = cnull.astype(np.int16)
            res[name] = {"min_z": float(mon), "p_min": pcal(mon, mnull), "null_min_z_q50_q01": [
                float(np.nanmedian(mnull)), float(np.nanpercentile(mnull, 1))],
                "where_min": [lib.WNAMES[wl[w]], lib.BAND_LABEL[c] if f != "Vn" else f"L{lib.NODE_L[c]} node "
                              f"{lib.NODE_K[c]} ({lib.NODE_FC[c]:g} Hz)"],
                "n_lt3": con, "p_n_lt3": pcal(con, cnull, lower=False),
                "null_n_lt3_mean_q99": [float(cnull.mean()), float(np.percentile(cnull, 99))],
                "max_z": float(Mon), "p_max": pcal(Mon, Mnull, lower=False), "n_gt3": Con,
                "p_n_gt3": pcal(Con, Cnull, lower=False), "null_n_gt3_mean": float(Cnull.mean()),
                "n_cells": int(np.isfinite(zo).sum())}
            for sw, wsub in SUBW.items():
                if set(wsub) <= set(wl):
                    k = [wl.index(x) for x in wsub]
                    res[name][f"n_lt3_{sw}"] = int(np.sum(zo[k] < -3))
                    cn = np.sum(zn.reshape((N, len(wl), -1))[:, k] < -3, (1, 2))
                    res[name][f"p_n_lt3_{sw}"] = pcal(res[name][f"n_lt3_{sw}"], cn, lower=False)
            srt = np.sort(mnull)                                   # per-stack calibrated p of its own min z
            pn[name] = (res[name]["p_min"], (np.searchsorted(srt, mnull, side="right")) / N)
            srt = np.sort(cnull)
            pn[name + "#count"] = (res[name]["p_n_lt3"], 1 - np.searchsorted(srt, cnull, side="left") / N)
    glob = {}
    for label, sel in (("post", "_post"), ("mirror", "_mirror"), ("all", "")):
        for kind, suf in (("min_z", ""), ("count", "#count")):
            keys = [k for k in pn if k.endswith(suf) and (sel in k) and (("#" in k) == (suf != ""))]
            pon = min(pn[k][0] for k in keys)
            pnull = np.min([pn[k][1] for k in keys], 0)
            glob[f"{kind}_{label}"] = {"global_p": float((np.sum(pnull <= pon) + 1) / (N + 1)), "min_test_p": pon,
                                       "tests": len(keys)}
    # total count of z < -3 cells over all families (crude, families overlap)
    tot_on = sum(int(np.sum(Z[f][0] < -3)) for f in lib.FAMILIES)
    tot_null = sum(np.sum(Z[f][1].reshape(N, -1) < -3, 1) for f in lib.FAMILIES)
    glob["total_n_lt3"] = {"on": tot_on, "null_mean": float(tot_null.mean()), "p": pcal(tot_on, tot_null, False)}
    tot_on = sum(int(np.sum(Z[f][0] > 3)) for f in lib.FAMILIES)
    tot_null = sum(np.sum(Z[f][1].reshape(N, -1) > 3, 1) for f in lib.FAMILIES)
    glob["total_n_gt3"] = {"on": tot_on, "null_mean": float(tot_null.mean()), "p": pcal(tot_on, tot_null, False)}
    return {"tests": res, "global": glob}


def main():
    rows = [stack.event_rows(n) for n in NAMES]
    out, npz = {}, {}
    # reproduction check against the committed results
    R = np.load(stack.HERE.parent / "results.npz")
    Z, on = prereg_stats(rows, draws(False))
    out["repro"] = {f: {"on_max_rel_diff": float(np.nanmax(np.abs(on[f] - R[f"{f}_on"]) /
                                                          np.maximum(np.abs(R[f"{f}_on"]), 1e-12))),
                        "z_max_abs_diff": float(np.nanmax(np.abs(Z[f][0] - R[f"{f}_z"])))} for f in lib.FAMILIES}
    print("repro", json.dumps(out["repro"]), flush=True)
    out["prereg"] = calibrate(Z, npz, "prereg")
    for f in lib.FAMILIES:
        npz[f"prereg_{f}_z"] = Z[f][0]
    print("prereg", json.dumps(out["prereg"]["global"]), flush=True)
    Zr = rank_stats(rows, draws(False))
    out["rank"] = calibrate(Zr, npz, "rank")
    for f in lib.FAMILIES:
        npz[f"rank_{f}_z"] = Zr[f][0]
    print("rank", json.dumps(out["rank"]["global"]), flush=True)
    del Z, Zr
    idx = draws(True)
    el = [eligible(n) for n in NAMES]
    out["matched_null"] = {"fake_frac_eligible": float(np.mean(np.concatenate(el))),
                           "on_events_with_flag_in_protect": int(sum(not eligible_on(n) for n in NAMES))}
    Zm, _ = prereg_stats(rows, idx)
    out["prereg_matched"] = calibrate(Zm, npz, "prereg_matched")
    for f in lib.FAMILIES:
        npz[f"prereg_matched_{f}_z"] = Zm[f][0]
    print("prereg matched", json.dumps(out["prereg_matched"]["global"]), flush=True)
    del Zm
    Zrm = rank_stats(rows, idx)
    out["rank_matched"] = calibrate(Zrm, npz, "rank_matched")
    for f in lib.FAMILIES:
        npz[f"rank_matched_{f}_z"] = Zrm[f][0]
    print("rank matched", json.dumps(out["rank_matched"]["global"]), flush=True)
    (OUT / "calib.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(OUT / "calib.npz", **npz)


def eligible_on(name):
    p = stack.PRM[name]
    m = json.loads((RAW / f"{name}-raw_mask.json").read_text())
    a, b = p["protect"]
    return not any(f["end"] >= a and f["start"] <= b for ifo in ("H1", "L1") for f in m[ifo]["flags"])


if __name__ == "__main__":
    main()
