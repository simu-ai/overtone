"""Per-event parameters of the wavelet study -> ../params.json: per-detector reference time (envelope peak of the
whitened template), protect (p0, p1), amplitude refit, f220 / tau220 (injections only), ringdown SNRs and 300 fake
times (prereg.json).

uv run python docs/research/wavelet/code/params.py"""
import json
from pathlib import Path

import numpy as np
import scipy.signal as ss

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RAW = ROOT / "data" / "raw"
SUB = json.loads((ROOT / "docs/research/subsets/params.json").read_text())
OUT = HERE.parent / "params.json"
NFAKE, GRID, EDGE = 300, 0.25, 16.0
PRE, POST = 70.0, 6.0            # stretch [r + p0 - PRE, r + POST]
MSUN_S = 4.925490947e-6


def qnm(final_mass_det_msun, a):
    """(f220 Hz, tau220 s): Berti, Cardoso & Will 2006 fits."""
    Mf = final_mass_det_msun * MSUN_S
    f = (1.5251 - 1.1568 * (1 - a) ** 0.1292) / (2 * np.pi * Mf)
    Q = 0.7 + 1.4187 * (1 - a) ** -0.4990
    return f, Q / (np.pi * f)


def one(name):
    with np.load(RAW / f"{name}-raw.npz") as z:
        d = {k: z[k] for k in z.files if not k.endswith("white16")}
    s = json.loads((RAW / f"{name}-raw_summary.json").read_text())
    p = SUB[name]
    f220, tau = qnm(p["final_mass"], p["final_spin"])
    gps = float(d["gps"])
    p0, p1 = (float(v) for v in d["protect"])
    out = {"f220": float(f220), "tau220": float(tau), "M_s": p["total_mass"] * MSUN_S, "protect": [p0, p1],
           "amplitude": s["amplitude"], "network_snr": s["network_snr"], "run": p["run"], "peak": {}, "rho_rd": {}}
    lo, hi = -np.inf, np.inf
    for ifo in ("H1", "L1"):
        fs = float(d[f"{ifo}_fs"])
        t0 = float(d[f"{ifo}_t0"]) - gps
        xt = d[f"{ifo}_template_near"].astype(np.float64)
        tn = t0 + (int(d[f"{ifo}_near_start"]) + np.arange(len(xt))) / fs
        k = int(np.argmax(np.abs(ss.hilbert(xt))))
        out["peak"][ifo] = float(tn[k])
        out["rho_rd"][ifo] = float(np.sqrt(np.sum(xt[k:] ** 2)))
        lo = max(lo, t0 + EDGE + PRE - p0 + 1)
        hi = min(hi, t0 + int(d[f"{ifo}_n"]) / fs - EDGE - POST - 1)
    grid = np.arange(np.ceil(lo / GRID), np.floor(hi / GRID) + 1) * GRID
    # fake stretch [f + p0 - PRE, f + POST] (+-1 s for peak offsets) disjoint from the real [p0 - 2, POST]
    bad = (grid + POST + 1 > p0 - 2) & (grid + p0 - PRE - 1 < POST)
    grid = grid[~bad]
    rng = np.random.default_rng(int(gps * 10) % 2 ** 32 + 7)
    out["fakes"] = np.sort(rng.choice(grid, NFAKE, replace=False)).tolist()
    out["n_fake_grid"] = int(len(grid))
    return out


def main():
    names = sorted(p.name[:-8] for p in RAW.glob("*-raw.npz"))
    res = {n: one(n) for n in names}
    OUT.write_text(json.dumps(res, indent=1))
    A = {n: round(r["amplitude"], 3) for n, r in res.items() if abs(r["amplitude"] - 1) > 0.2}
    print(len(res), "events; min fake grid", min(r["n_fake_grid"] for r in res.values()), "; |A-1| > 0.2:", A)


if __name__ == "__main__":
    main()
