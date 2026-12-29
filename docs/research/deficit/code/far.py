"""Post-hoc, 2026-12-29: does the on-source deficit shrink with distance from the merger? (explanation B)

Per detector-event, at the merger and at every 2nd fake merger time (150, spread over the span; the fixed null's zone
gating, prep.RefDet), the stretch [r + p0' - 70, r + 36] is transformed as in the study (sym8, levels 3-8). The
reference-stretch normalisation cannot be used for windows inside [p0' - 64, p0' - 4), so here every coefficient is
divided by its node's whole-span off-source rms (prep.describe, ``<ifo>_desc_rms``; the same for all reference times
of a detector-event). Per window (DWIN, relative to r = the template peak) and band: n, sum u^2, counts |u| > 3, 4.
Reference times whose stretch leaves the data are NaN (short-lead events lose their early windows).

uv run python docs/research/deficit/code/far.py [--workers 4]  ->  <scratch>/deficit/far.npz"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WCODE = HERE.parents[1] / "wavelet" / "code"
sys.path.insert(0, str(WCODE))
import numpy as np  # noqa: E402

import lib  # noqa: E402

SCR = Path(os.environ.get("WAVELET", "/private/tmp/claude-501/s/888114121113/scratchpad/wavelet"))
DOUT = SCR.parent / "deficit"
POST = 36.0
# windows relative to r; "p" entries are offsets from p0' (p0 - peak), others from r
DWIN = [("p", -64, -48), ("p", -48, -32), ("p", -32, -20), ("p", -20, -10), ("p", -10, -4), ("p", -4, 0),
        ("r", 0, 1), ("r", 1, 6), ("r", 6, 10), ("r", 10, 20), ("r", 20, 30)]
DLAB = ["p0-64..-48", "p0-48..-32", "p0-32..-20", "p0-20..-10", "p0-10..-4", "p0-4..p0 (mirror)", "0..1 s",
        "1..6 s", "6..10 s", "10..20 s", "20..30 s"]
STEP = 2


def bounds(p0r):
    return np.array([(p0r + a, p0r + b) if k == "p" else (a, b) for k, a, b in DWIN], float)


def one_ref(det, r, p0r, sig):
    out = np.full((len(DWIN), lib.NB, 4), np.nan)
    i0 = int(np.floor(((r + p0r - 70) - det.t0) * lib.FS / 256)) * 256
    L = int(np.ceil((POST - p0r + 70) * lib.FS / 256)) * 256
    if i0 < 0 or i0 + L > det.n:
        return out
    c = lib.wpt(det.x[i0:i0 + L])
    t_rel0 = det.t0 + i0 / lib.FS - r
    bd = bounds(p0r)
    out[:] = 0
    for j in lib.LEVELS:
        C = c[j]
        nk, nj = C.shape
        good = (~det.bad_level(i0, j, nj)).astype(np.float64)
        s = sig[lib.LEVEL_SL[j]]
        U2 = (C / s[:, None]) ** 2
        lo, hi = lib._ranges(i0, j, t_rel0, bd)
        lo, hi = np.clip(lo, 0, nj), np.clip(hi, 0, nj)
        mom = np.stack([np.broadcast_to(good, U2.shape), U2 * good, (U2 > 9) * good, (U2 > 16) * good], 2)
        cm = np.concatenate([np.zeros((nk, 1, 4)), np.cumsum(mom, 1)], 1)
        rr = np.arange(nk)[None, :]
        win = cm[rr, hi] - cm[rr, lo]                       # (nwin, nk, 4)
        bidx = lib.NODE_BAND[lib.LEVEL_SL[j]]
        for b in np.unique(bidx):
            out[:, b] = win[:, bidx == b].sum(1)
    return out


def one(name):
    import prep
    prm = prep.PRM[name]
    z = np.load(SCR / "feat" / f"{name}.npz")
    trefs = np.concatenate([[0.0], np.array(prm["fakes"])[::STEP]])
    res, r = {}, None
    for ifo in ("H1", "L1"):
        rd = prep.RefDet(name, ifo, r)
        r = rd.r
        pk = prm["peak"][ifo]
        p0r = prm["protect"][0] - pk
        sig = z[f"{ifo}_desc_rms"].astype(np.float64)
        A = np.zeros((len(trefs), len(DWIN), lib.NB, 4), np.float32)
        for i, tr in enumerate(trefs):
            with rd.at(tr) as det:
                A[i] = one_ref(det, tr + pk, p0r, sig)
        res[ifo] = A
        del rd
    return name, res


if __name__ == "__main__":
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("events", nargs="*")
    a = ap.parse_args()
    PRM = json.loads((WCODE.parent / "params.json").read_text())
    names = a.events or sorted(PRM)
    DOUT.mkdir(parents=True, exist_ok=True)
    acc = []
    with ProcessPoolExecutor(a.workers) as ex:
        for name, o in ex.map(one, names):
            acc += [o["H1"], o["L1"]]
            print(name, flush=True)
    np.savez(DOUT / ("far.npz" if not a.events else "far_test.npz"), names=np.repeat(names, 2),
             ifos=np.tile(["H1", "L1"], len(names)), A=np.stack(acc))
    print("done")
