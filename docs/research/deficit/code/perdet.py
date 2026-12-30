"""Post-hoc, 2026-12-29: per detector-event quantities for explanations A (template absorption) and B (selection).

Per detector-event (226), from the wavelet study's features (<scratch>/wavelet/feat) and the raw files:
- per row (on-source + 300 fakes), window and band: V = mean u'^2, the tail fractions T3 / T4 (|u'| > 3, 4, window
  minus reference), the signed AD; each converted to the normal score of its rank among the event's 301 rows;
- the on-source |u'| histogram and the fakes' median per-bin fraction (shape of the deficit);
- the whitened LVK template's energy in each window and band, in u' units (the same transform, coefficient selection,
  gating and per-node reference rms as the data: lib.features on the template stretch), and its total energy.

uv run python docs/research/deficit/code/perdet.py [--workers 4]  ->  <scratch>/deficit/perdet.npz"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WCODE = HERE.parents[1] / "wavelet" / "code"
sys.path.insert(0, str(WCODE))
import numpy as np  # noqa: E402
from scipy.special import ndtri  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import lib  # noqa: E402

SCR = Path(os.environ.get("WAVELET", "/private/tmp/claude-501/s/888114121113/scratchpad/wavelet"))
DOUT = SCR.parent / "deficit"
K3 = int(np.flatnonzero(lib.HIST == 3.0)[0])
K4 = int(np.flatnonzero(lib.HIST == 4.0)[0])


def scores(S):
    fin = np.isfinite(S)
    rk = rankdata(np.where(fin, S, -np.inf), axis=0)
    return np.where(fin, ndtri((rk - 0.5) / S.shape[0]), 0.0).astype(np.float16)


def template_cells(name, ifo, r, sig_on):
    import prep
    prm = prep.PRM[name]
    rd = prep.RefDet(name, ifo, r)
    d = rd.r[ifo]
    tpl = np.zeros(rd.n)
    tpl[d["near_start"]:d["near_start"] + len(d["template_near"])] = d["template_near"]
    pk = prm["peak"][ifo]
    p0r = prm["protect"][0] - pk
    with rd.at(0.0) as det:
        fb = det.fallback_bounds(pk, p0r)
        i0, L = det.stretch(pk, p0r, fb)
        sig, o = {}, 0
        for j in lib.LEVELS:
            sig[j] = sig_on[o:o + 2 ** j]
            o += 2 ** j
        f = lib.features(det, pk, p0r, coeffs=lib.wpt(tpl[i0:i0 + L]), i0=i0, sig=sig)
    return f["band"][..., 1], float(np.sum(tpl[i0:i0 + L] ** 2)), rd.r


def one(name):
    from overtone import rawpath
    z = np.load(SCR / "feat" / f"{name}.npz")
    r = rawpath.load(prep_raw(), name)
    out = {}
    for ifo in ("H1", "L1"):
        B = z[f"{ifo}_band"].astype(np.float64)                 # (301, NW, NB, 15)
        R = z[f"{ifo}_ref"].astype(np.float64)                  # (301, NB, 14)
        n, s2, h = B[..., 0], B[..., 1], B[..., 3:]
        nr, hr = R[..., 0], R[..., 2:]
        with np.errstate(invalid="ignore", divide="ignore"):
            V = np.where(n > 0, s2 / n, np.nan)
            T3 = np.where(n > 0, h[..., K3:].sum(-1) / n - (hr[..., K3:].sum(-1) / nr)[:, None], np.nan)
            T4 = np.where(n > 0, h[..., K4:].sum(-1) / n - (hr[..., K4:].sum(-1) / nr)[:, None], np.nan)
            AD = np.where(n > 0, lib.ad_signed(h, np.broadcast_to(hr[:, None], h.shape)), np.nan)
            frac = h / n[..., None]
        out[ifo] = {"sV": scores(V), "sT3": scores(T3), "sT4": scores(T4), "sAD": scores(AD),
                    "V": V.astype(np.float32), "n": n[0].astype(np.float32), "h_on": h[0].astype(np.float32),
                    "frac_fake_med": np.nanmedian(frac[1:], 0).astype(np.float32),
                    "h_fake_mean": np.nanmean(h[1:], 0).astype(np.float32)}
        Et, Etot, r = template_cells(name, ifo, r, z[f"{ifo}_sig_on"])
        out[ifo]["Etpl"], out[ifo]["Etot"] = Et.astype(np.float32), Etot
    return name, out


def prep_raw():
    return HERE.parents[3] / "data" / "raw"


if __name__ == "__main__":
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    PRM = json.loads((WCODE.parent / "params.json").read_text())
    names = sorted(PRM)
    DOUT.mkdir(parents=True, exist_ok=True)
    acc = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, o in ex.map(one, names):
            for ifo in ("H1", "L1"):
                for k, v in o[ifo].items():
                    acc.setdefault(k, []).append(v)
            print(name, flush=True)
    np.savez(DOUT / "perdet.npz", names=np.repeat(names, 2), ifos=np.tile(["H1", "L1"], len(names)),
             **{k: np.stack(v) for k, v in acc.items()})
    print("wrote", DOUT / "perdet.npz")
