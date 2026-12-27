"""Per-event parameters of the shortwin study -> ../params.json: M (detector-frame total mass, s), f220, tau220, the
per-detector reference time (envelope peak of the whitened template), ringdown and template SNRs, the amplitude
refit, and the 600 fake reference times (prereg.json).

uv run python docs/research/shortwin/code/params.py"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.signal as ss

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib  # noqa: E402

ROOT = HERE.parents[3]
RAW = ROOT / "data" / "raw"
SUB = json.loads((ROOT / "docs/research/subsets/params.json").read_text())
OUT = HERE.parent / "params.json"
EXCLUDE = {"GW230904_051013"}
NFAKE, GRID, HALFWIN, CLEAR, EDGE = 600, 0.25, 2.1, 1.0, 16.0


def one(name):
    with np.load(RAW / f"{name}-raw.npz") as z:
        d = {k: z[k] for k in z.files if not k.endswith("white16")}
    s = json.loads((RAW / f"{name}-raw_summary.json").read_text())
    p = SUB[name]
    f220, tau = lib.qnm(p["final_mass"], p["final_spin"])
    gps = float(d["gps"])
    p0, p1 = (float(v) for v in d["protect"])
    out = {"M_s": p["total_mass"] * lib.MSUN_S, "f220": float(f220), "tau220": float(tau),
           "final_spin": p["final_spin"], "total_mass": p["total_mass"], "protect": [p0, p1],
           "amplitude": s["amplitude"], "network_snr": s["network_snr"], "published_snr": p["snr"],
           "run": p["run"], "peak": {}, "rho_rd": {}, "rho_tpl": {}}
    lo, hi = -np.inf, np.inf
    for ifo in ("H1", "L1"):
        fs = float(d[f"{ifo}_fs"])
        t0 = float(d[f"{ifo}_t0"]) - gps
        xt = d[f"{ifo}_template_near"].astype(np.float64)
        tn = t0 + (int(d[f"{ifo}_near_start"]) + np.arange(len(xt))) / fs
        k = int(np.argmax(np.abs(ss.hilbert(xt))))
        out["peak"][ifo] = float(tn[k])
        out["rho_rd"][ifo] = float(np.sqrt(np.sum(xt[k:] ** 2)))
        out["rho_tpl"][ifo] = float(np.sqrt(np.sum(xt ** 2)))
        lo = max(lo, t0 + EDGE + HALFWIN)
        hi = min(hi, t0 + int(d[f"{ifo}_n"]) / fs - EDGE - HALFWIN)
    out["rho_rd_net"] = float(np.hypot(*out["rho_rd"].values()))
    grid = np.arange(np.ceil(lo / GRID), np.floor(hi / GRID) + 1) * GRID
    bad = (grid > p0 - 2 - HALFWIN - CLEAR) & (grid < p1 + 2 + HALFWIN + CLEAR)
    grid = grid[~bad]
    rng = np.random.default_rng(int(gps * 10) % 2 ** 32)
    out["fakes"] = np.sort(rng.choice(grid, NFAKE, replace=False)).tolist()
    out["n_fake_grid"] = int(len(grid))
    return out


def main():
    names = sorted(p.name[:-8] for p in RAW.glob("*-raw.npz"))
    res = {n: one(n) for n in names if n not in EXCLUDE}
    OUT.write_text(json.dumps(res, indent=1))
    A = {n: r["amplitude"] for n, r in res.items() if abs(r["amplitude"] - 1) > 0.2}
    print(len(res), "events; |A-1| > 0.2:", A)


if __name__ == "__main__":
    main()
