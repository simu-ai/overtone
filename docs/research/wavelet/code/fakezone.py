"""Fixed null (2026-12-28), descriptive: (1) how often the merger zone [t_ref - 1, t_ref + 0.5] holds a flagged
transient, at the real merger and at the fake merger times (mask records' flags); (2) where GW200220_124850 sits in
the fixed null: the K cell of the old minimum (post50_0.25, L7 16-32 Hz), the stacked on-source value against the
10 000 null stacks (stack.py's draws), and the detector-event's sum u'^4 against its own 300 fakes and all events'
fakes pooled -> ../fakezone.json.

uv run python docs/research/wavelet/code/fakezone.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import lib  # noqa: E402
import stack  # noqa: E402

RAW = HERE.parents[3] / "data" / "raw"
EVENT = "GW200220_124850"
WIN, BAND = "post50_0.25", "L7 16-32"


def zones():
    fake, real = [], []
    nf = 0
    for n, p in stack.PRM.items():
        m = json.loads((RAW / f"{n}-raw_mask.json").read_text())
        for ifo in ("H1", "L1"):
            fl = m[ifo]["flags"]
            z0, z1 = m[ifo]["settings"]["zone"]
            r = [f["peak_z"] for f in fl if f["in_zone"]]
            if r:
                real.append({"event": n, "ifo": ifo, "peak_z": max(r)})
            for t in p["fakes"]:
                nf += 1
                h = [f["peak_z"] for f in fl if f["end"] >= t + z0 and f["start"] <= t + z1]
                if h:
                    fake.append(max(h))
    fake = np.array(fake)
    return {"real_zones": 2 * len(stack.PRM), "real_flagged": real, "fake_zones": nf, "fake_flagged": len(fake),
            "fake_flagged_frac": len(fake) / nf, "fake_peak_z_q10_50_90_99": np.percentile(fake, [10, 50, 90, 99]).tolist(),
            "fake_peak_z_max": float(fake.max()), "fake_frac_peak_z_gt20": float(np.sum(fake > 20) / nf),
            "fake_frac_peak_z_gt100": float(np.sum(fake > 100) / nf)}


def kcell():
    w = lib.WNAMES.index(WIN)
    b = next(i for i, l in enumerate(lib.BAND_LABEL) if l.startswith(BAND))
    names = sorted(stack.PRM)
    sp = stack.split(np.arange(stack.D).reshape(1, -1))
    cols = np.r_[sp["bsum"][0][w, b, :3], sp["rsum"][0][b, :2]]
    rows = [np.asarray(stack.event_rows(n)[:, cols], np.float64) for n in names]
    rng = np.random.default_rng(stack.SEED)
    idx = np.stack([rng.integers(1, r.shape[0], stack.NNULL) for r in rows], 1)

    def K(a):
        return (a[..., 2] / a[..., 0]) / (a[..., 1] / a[..., 0]) ** 2 - a[..., 4] / a[..., 3]
    on = float(K(sum(r[0] for r in rows)))
    null = K(sum(r[idx[:, e]] for e, r in enumerate(rows)))
    out = {"cell": f"{WIN}, {lib.BAND_LABEL[b]}", "on": on, "null_median": float(np.median(null)),
           "null_q90_q99": np.percentile(null, [90, 99]).tolist(), "frac_null_ge_on": float(np.mean(null >= on))}
    pooled, own = [], {}
    for n in names:
        z = np.load(stack.SCR / "feat" / f"{n}.npz")
        for ifo in ("H1", "L1"):
            s4 = z[f"{ifo}_band"][:, w, b, 2].astype(np.float64)
            pooled.append(s4[1:])
            if n == EVENT:
                own[ifo] = s4
    pooled = np.concatenate(pooled)
    for ifo, s4 in own.items():
        out[f"{EVENT}_{ifo}"] = {"sum_u4_on": float(s4[0]), "own_fakes_max": float(s4[1:].max()),
                                 "own_fakes_frac_ge": float(np.mean(s4[1:] >= s4[0])),
                                 "pooled_fakes_n": int(len(pooled)), "pooled_n_ge": int(np.sum(pooled >= s4[0])),
                                 "pooled_frac_ge": float(np.mean(pooled >= s4[0]))}
    return out


if __name__ == "__main__":
    res = {"zones": zones(), "K_cell": kcell()}
    (HERE.parent / "fakezone.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
