"""Stack the per-event features over events and detectors, on-source and in 10000 null stacks of fake merger times;
per-cell z, per-test max z and p, global p (prereg.json) -> ../results[_trim][_noout][_drop].json / .npz.

uv run python docs/research/wavelet/code/stack.py [--noout] [--drop EVENT ...] [--trim]"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import lib  # noqa: E402

SCR = Path(os.environ.get("WAVELET", "/private/tmp/claude-501/s/888114121113/scratchpad/wavelet"))
PRM = json.loads((HERE.parent / "params.json").read_text())
NNULL, CHUNK, SEED = 10000, 1000, 20261228
OUTLIERS = sorted(n for n, p in PRM.items() if abs(p["amplitude"] - 1) > 0.2)

# layout of the per-event row: vsum, vcnt (NW, NN); bsum (NW, NB, 3+NH); rsum (NB, 2+NH); csum, ccnt (NW, NB)
SHAPES = {"vsum": (lib.NW, lib.NN), "vcnt": (lib.NW, lib.NN), "bsum": (lib.NW, lib.NB, 3 + lib.NH),
          "rsum": (lib.NB, 2 + lib.NH), "csum": (lib.NW, lib.NB), "ccnt": (lib.NW, lib.NB)}
OFF, D = {}, 0
for _k, _s in SHAPES.items():
    OFF[_k] = (D, D + int(np.prod(_s)))
    D = OFF[_k][1]


def trimmed(z, ifo):
    """(vnode, band, ref) of one detector with the single largest u'^2 of every cell removed (secondary,
    not pre-registered): per node and window for Vn, per band and window (and in the reference) for the rest."""
    V = z[f"{ifo}_vnode"].astype(np.float64)
    B = z[f"{ifo}_band"].astype(np.float64)
    R = z[f"{ifo}_ref"].astype(np.float64)
    n = z[f"{ifo}_ncnt"].astype(np.float64)                     # (nr, NW, NN)
    m = z[f"{ifo}_vmax"].astype(np.float64)                     # (nr, NW + 1, NN)
    with np.errstate(invalid="ignore", divide="ignore"):
        V = np.where(n >= 2, (np.nan_to_num(V) * n - m[:, :lib.NW]) / (n - 1), np.nan)
    bm = np.zeros(B.shape[:-1])                                 # (nr, NW, NB) largest u'^2 per band
    rm = np.zeros(R.shape[:-1])                                 # (nr, NB)
    for b in range(lib.NB):
        k = lib.NODE_BAND == b
        bm[..., b] = m[:, :lib.NW, k].max(-1)
        rm[..., b] = m[:, lib.NW, k].max(-1)

    def drop(H, cnt, mx):
        hb = np.clip(np.searchsorted(lib.HIST, np.sqrt(mx), side="right") - 1, 0, lib.NH - 1)
        have = cnt > 0
        H = H.copy()
        np.put_along_axis(H, hb[..., None], np.take_along_axis(H, hb[..., None], -1) - have[..., None], -1)
        return H, have

    hB, have = drop(B[..., 3:], B[..., 0], bm)
    B = np.concatenate([(B[..., 0] - have)[..., None], (B[..., 1] - bm * have)[..., None],
                        (B[..., 2] - bm ** 2 * have)[..., None], hB], -1)
    hR, have = drop(R[..., 2:], R[..., 0], rm)
    R = np.concatenate([(R[..., 0] - have)[..., None], (R[..., 1] - rm ** 2 * have)[..., None], hR], -1)
    return V.astype(np.float32), B, R


def event_rows(name, trim=False):
    """(301, D) float32: row 0 on-source, rows 1.. the fakes; detectors summed (C: min over detectors). ``trim``:
    the secondary outlier-robust variant (:func:`trimmed`)."""
    sub = "stk_trim" if trim else "stk"
    out = SCR / sub / f"{name}.npy"
    if out.exists():
        return np.load(out, mmap_mode="r")
    z = np.load(SCR / "feat" / f"{name}.npz")
    if trim:
        tH, tL = trimmed(z, "H1"), trimmed(z, "L1")
        V = np.stack([tH[0], tL[0]], 1)
        B = np.stack([tH[1], tL[1]], 1)
        R = np.stack([tH[2], tL[2]], 1)
    else:
        V = np.stack([z["H1_vnode"], z["L1_vnode"]], 1)            # (nr, 2, NW, NN)
        B = np.stack([z["H1_band"], z["L1_band"]], 1).astype(np.float64)
        R = np.stack([z["H1_ref"], z["L1_ref"]], 1).astype(np.float64)
    nr = V.shape[0]
    row = np.zeros((nr, D), np.float32)
    fin = np.isfinite(V)
    parts = {"vsum": np.where(fin, V, 0).sum(1), "vcnt": fin.sum(1), "bsum": B.sum(1), "rsum": R.sum(1)}
    with np.errstate(invalid="ignore", divide="ignore"):
        vd = np.where(B[..., 0] > 0, B[..., 1] / B[..., 0], np.nan)  # (nr, 2, NW, NB)
    both = np.isfinite(vd).all(1)
    parts["csum"] = np.where(both, np.nanmin(np.where(np.isfinite(vd), vd, np.inf), 1), 0)
    parts["ccnt"] = both
    for k, v in parts.items():
        a, b = OFF[k]
        row[:, a:b] = v.reshape(nr, -1)
    (SCR / sub).mkdir(exist_ok=True)
    np.save(out, row)
    return np.load(out, mmap_mode="r")


def split(acc):
    return {k: acc[..., a:b].reshape(acc.shape[:-1] + SHAPES[k]) for k, (a, b) in OFF.items()}


def stats(acc):
    return lib.stack_stats(**split(acc))


def run(names, tag, trim=False):
    rows = [event_rows(n, trim) for n in names]
    rng = np.random.default_rng(SEED)
    idx = np.stack([rng.integers(1, r.shape[0], NNULL) for r in rows], 1)   # (NNULL, nev)
    on = stats(np.sum([r[0].astype(np.float64) for r in rows], 0))
    null = {f: np.zeros((NNULL,) + v.shape, np.float32) for f, v in on.items()}
    for c0 in range(0, NNULL, CHUNK):
        acc = np.zeros((CHUNK, D))
        for e, r in enumerate(rows):
            acc += r[idx[c0:c0 + CHUNK, e]]
        s = stats(acc)
        for f in null:
            null[f][c0:c0 + CHUNK] = s[f]
        print(tag, "null", c0 + CHUNK, flush=True)
    res, npz = {"events": len(names), "tag": tag, "tests": {}}, {}
    gmin = {}
    for f in lib.FAMILIES:
        mu = np.nanmean(null[f], 0)
        sd = np.nanstd(null[f], 0)
        ok = np.isfinite(on[f]) & (sd > 0) & (np.isfinite(null[f]).mean(0) > 0.99)
        with np.errstate(invalid="ignore", divide="ignore"):
            zon = np.where(ok, (on[f] - mu) / sd, np.nan)
            znull = np.where(ok[None], (null[f] - mu) / sd, np.nan)
        npz[f"{f}_on"], npz[f"{f}_mu"], npz[f"{f}_sd"], npz[f"{f}_z"] = on[f], mu, sd, zon
        for part, wl in (("post", lib.POSTW), ("mirror", lib.MIRW)):
            zo = zon[wl]
            zn = znull[:, wl].reshape(NNULL, -1)
            mon = np.nanmax(zo)
            mnull = np.nanmax(zn, 1)
            p = float((np.sum(mnull >= mon) + 1) / (NNULL + 1))
            w, c = np.unravel_index(np.nanargmax(zo), zo.shape)
            cell = (lib.BAND_LABEL[c] if f != "Vn" else
                    f"L{lib.NODE_L[c]} node {lib.NODE_K[c]} ({lib.NODE_FC[c] - 1024 / 2 ** lib.NODE_L[c]:g}-"
                    f"{lib.NODE_FC[c] + 1024 / 2 ** lib.NODE_L[c]:g} Hz)")
            name = f"{f}_{part}"
            npz[f"{name}_nullmax"] = mnull.astype(np.float32)
            res["tests"][name] = {"max_z": float(mon), "p": p, "window": lib.WNAMES[wl[w]], "cell": cell,
                                  "on": float(on[f][wl[w], c]), "null_mean": float(mu[wl[w], c]),
                                  "null_sd": float(sd[wl[w], c]), "null_max_z_median": float(np.nanmedian(mnull)),
                                  "min_z": float(np.nanmin(zo)), "n_cells": int(np.isfinite(zo).sum())}
            # per-null-stack p of its own max z, for the min-p calibration
            srt = np.sort(mnull)
            gmin[name] = (p, 1 - np.searchsorted(srt, mnull, side="left") / NNULL)
    for label, keys in (("global_p_post", [k for k in gmin if k.endswith("_post")]), ("global_p_all", list(gmin))):
        pon = min(gmin[k][0] for k in keys)
        pn = np.min([gmin[k][1] for k in keys], 0)
        res[label] = float((np.sum(pn <= pon) + 1) / (NNULL + 1))
        res[label + "_min_test_p"] = pon
    # descriptive: near-merger deficit in V (band-mean on/null per window)
    res["V_on_over_null_bandmean"] = {lib.WNAMES[w]: float(np.nanmean(on["V"][w] / npz["V_mu"][w]))
                                      for w in range(lib.NW)}
    return res, npz


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--noout", action="store_true")
    ap.add_argument("--drop", nargs="*", default=[], help="descriptive: leave these events out too")
    ap.add_argument("--trim", action="store_true", help="secondary: drop each detector-event cell's largest u'")
    a = ap.parse_args()
    names = sorted(PRM)
    tag = "trim" if a.trim else "all"
    if a.noout:
        names, tag = [n for n in names if n not in OUTLIERS], "noout"
    if a.drop:
        names, tag = [n for n in names if n not in a.drop], tag + "_drop_" + "_".join(a.drop)
    res, npz = run(names, tag, a.trim)
    res["outliers"] = {n: PRM[n]["amplitude"] for n in OUTLIERS}
    res["dropped"] = a.drop
    sfx = ("_trim" if a.trim else "") + ("_noout" if a.noout else "") + ("_drop" if a.drop else "")
    (HERE.parent / f"results{sfx}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(HERE.parent / f"results{sfx}.npz", **npz)
    print(json.dumps({k: v for k, v in res.items() if k != "tests"}, indent=1))
    for k, v in res["tests"].items():
        print(f"{k:10s} maxz {v['max_z']:6.2f} p {v['p']:.3f}  {v['window']:12s} {v['cell']}")
