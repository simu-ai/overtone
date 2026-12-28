"""Wavelet-packet features (lib.py) of every event at its merger and its 300 fake merger times, plus the off-source
normalisation check -> <scratch>/wavelet/feat/<EVENT>.npz. Fixed null (2026-12-28): each reference time is gated
by the mask with its merger zone at that (fake) merger time (RefDet, overtone.combine.zone_window); per node and
window also the count and the largest u'^2 (for the trimmed secondary variant, stack.py --trim).

uv run python docs/research/wavelet/code/prep.py [--workers 4] [EVENT ...]"""
import argparse
import json
import os
import sys
import time
import warnings
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import lib  # noqa: E402

ROOT = HERE.parents[3]
RAW = ROOT / "data" / "raw"
SCR = Path(os.environ.get("WAVELET", "/private/tmp/claude-501/s/888114121113/scratchpad/wavelet"))
PRM = json.loads((HERE.parent / "params.json").read_text())
DESC_BINS = np.linspace(0, 12, 481)          # |u| histogram for the robust sigma


def load_det(name, ifo, r=None):
    """(Det gated by the stored mask, as on-source, rawpath record). Superseded for the features by RefDet (the
    fixed null); kept for the bit-identity check."""
    from overtone import rawpath
    from overtone.combine import gate_window
    r = r or rawpath.load(RAW, name)
    d = r[ifo]
    fs, n = d["fs"], d["n"]
    x = d["white"].astype(np.float64)
    x[d["near_start"]:d["near_start"] + len(d["near"])] = d["near"]
    t0 = d["t0"] - r["gps"]
    t = t0 + np.arange(n) / fs
    m = r["mask"][ifo]
    w = gate_window(t, [tuple(g) for g in m["gates"]], m["taper"])
    del t
    return lib.Det(x * w, w, t0, fs), r


class RefDet:
    """One detector whose gating follows the reference time (fixed null, 2026-12-28): ``with rd.at(t_ref) as det``
    gives a lib.Det gated by combine.zone_window(mask, t, t_ref), i.e. the merger zone [t_ref - 1, t_ref + 0.5]
    ungated as for the real merger (t_ref = 0: the stored mask, bit for bit) and the real merger's zone gated like
    any other time when t_ref is a fake. The base is the no-zone window; ``at`` patches the zone in and out."""
    PAD = 0.5                                       # s of margin around [z0 - taper, z1 + taper] in the patch

    def __init__(self, name, ifo, r=None):
        from overtone import rawpath
        from overtone.combine import zone_window
        r = r or rawpath.load(RAW, name)
        self.r = r
        d = r[ifo]
        self.fs, self.n = d["fs"], d["n"]
        x = d["white"].astype(np.float64)
        x[d["near_start"]:d["near_start"] + len(d["near"])] = d["near"]
        self.t0 = d["t0"] - r["gps"]
        self.rec = r["mask"][ifo]
        t = self.t0 + np.arange(self.n) / self.fs
        w = zone_window(self.rec, t, None)
        del t
        self.raw, self.w = x, w
        self.det = lib.Det(x * w, w, self.t0, self.fs)

    def _range(self, t_ref):
        z0, z1 = self.rec["settings"]["zone"]
        tap = self.rec["taper"]
        i0 = max(0, int(np.floor((t_ref + z0 - tap - self.PAD - self.t0) * self.fs)))
        i1 = min(self.n, int(np.ceil((t_ref + z1 + tap + self.PAD - self.t0) * self.fs)) + 1)
        return i0, i1

    @contextmanager
    def at(self, t_ref):
        from overtone.combine import zone_window
        i0, i1 = self._range(t_ref)
        det = self.det
        if i1 <= i0:
            yield det
            return
        t = self.t0 + (i0 + np.arange(i1 - i0)) / self.fs
        w = zone_window(self.rec, t, t_ref)
        dbad = np.cumsum((w < 1.0).astype(np.int64) - (self.w[i0:i1] < 1.0))
        changed = dbad.any() or np.any(w != self.w[i0:i1])
        if changed:
            det.x[i0:i1] = self.raw[i0:i1] * w
            det.badcum[i0 + 1:i1 + 1] += dbad
            det.badcum[i1 + 1:] += dbad[-1]
        try:
            yield det
        finally:
            if changed:
                det.x[i0:i1] = self.raw[i0:i1] * self.w[i0:i1]
                det.badcum[i0 + 1:i1 + 1] -= dbad
                det.badcum[i1 + 1:] -= dbad[-1]


def describe(det, protect, chunk=128.0, trim=4.0):
    """Off-source per-node moments over the whole span's clean coefficients (>= 16 s inside, outside
    [p0 - 5, p1 + 5]), in chunks: n, sum c^2, sum c^4, and a |c| histogram (robust sigma; tail fractions
    |c| > 3, 4, 5 rms, interpolated on the 0.025-wide bins)."""
    L = int(chunk * lib.FS) // 256 * 256
    step = L - 2 * int(trim * lib.FS) // 256 * 256
    tr = (L - step) // 2
    S = np.zeros((lib.NN, 3))
    H = np.zeros((lib.NN, len(DESC_BINS) - 1))
    for i0 in range(0, det.n - L + 1, step):
        c = lib.wpt(det.x[i0:i0 + L])
        for j in lib.LEVELS:
            C = c[j]
            nj = C.shape[1]
            cen = i0 + np.arange(nj) * 2 ** j + lib.DELTA[j].mean()
            t = det.t0 + cen / lib.FS
            ok = ~det.bad_level(i0, j, nj) & (cen >= i0 + tr) & (cen < i0 + L - tr)
            ok &= (t >= det.t0 + 16) & (t <= det.t0 + det.n / lib.FS - 16)
            ok &= ~((t >= protect[0] - 5) & (t <= protect[1] + 5))
            Cg = C[:, ok]
            sl = lib.LEVEL_SL[j]
            S[sl, 0] += Cg.shape[1]
            S[sl, 1] += (Cg ** 2).sum(1)
            S[sl, 2] += (Cg ** 4).sum(1)
            for k in range(C.shape[0]):
                H[sl.start + k] += np.histogram(np.abs(Cg[k]), DESC_BINS)[0]
    rms = np.sqrt(S[:, 1] / S[:, 0])
    kurt = (S[:, 2] / S[:, 0]) / (S[:, 1] / S[:, 0]) ** 2 - 3
    cdf = np.cumsum(H, 1) / H.sum(1, keepdims=True)
    med = np.array([np.interp(0.5, cdf[k], DESC_BINS[1:]) for k in range(lib.NN)])
    sf = 1 - cdf                                    # survival at the bins' upper edges, interpolated at x rms
    tails = np.array([[np.interp(x * rms[k], DESC_BINS[1:], sf[k]) for x in (3, 4, 5)] for k in range(lib.NN)])
    return {"n": S[:, 0], "rms": rms, "rsig": med * 1.482602, "kurt": kurt, "tails": tails}


def one(name):
    t_start = time.time()
    prm = PRM[name]
    fakes = np.array(prm["fakes"])
    out, r = {}, None
    for ifo in ("H1", "L1"):
        rd = RefDet(name, ifo, r)
        r = rd.r
        pk = prm["peak"][ifo]
        p0r = prm["protect"][0] - pk
        trefs = np.concatenate([[0.0], fakes])               # zone reference: the (fake) merger time
        V = np.zeros((len(trefs), lib.NW, lib.NN), np.float32)
        B = np.zeros((len(trefs), lib.NW, lib.NB, 3 + lib.NH), np.float32)
        R = np.zeros((len(trefs), lib.NB, 2 + lib.NH), np.float32)
        NC = np.zeros((len(trefs), lib.NW, lib.NN), np.uint16)
        VM = np.zeros((len(trefs), lib.NW + 1, lib.NN), np.float32)
        for i, tr in enumerate(trefs):
            with rd.at(tr) as det:
                f = lib.features(det, tr + pk, p0r)
            V[i], B[i], R[i], NC[i], VM[i] = f["vnode"], f["band"], f["ref"], f["ncnt"], f["vmax"]
            if i == 0:
                out[f"{ifo}_sig_on"] = np.concatenate([f["sig"][j] for j in lib.LEVELS])
        for k, v in (("vnode", V), ("band", B), ("ref", R), ("ncnt", NC), ("vmax", VM)):
            out[f"{ifo}_{k}"] = v
        with rd.at(0.0) as det:
            d = describe(det, prm["protect"])
        for k, v in d.items():
            out[f"{ifo}_desc_{k}"] = v
        del rd
    np.savez(SCR / "feat" / f"{name}.npz", **out)
    return name, time.time() - t_start


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    (SCR / "feat").mkdir(parents=True, exist_ok=True)
    names = a.events or sorted(PRM)
    if not a.redo:
        names = [n for n in names if not (SCR / "feat" / f"{n}.npz").exists()]
    if a.workers == 1:
        for n in names:
            print(*one(n), flush=True)
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            for name, dt in ex.map(one, names):
                print(f"{name}: {dt:.0f} s", flush=True)
