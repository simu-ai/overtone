"""Post-hoc, 2026-12-29 (explanation B, direct): transient-mask flags (overtone.combine.transient_mask, any peak z /
> 6 / > 20) overlapping windows around the real merger vs the same windows at the 300 fake merger times; Poisson p of
the on-source count given the fake rate -> ../flags.json.

uv run python docs/research/deficit/code/flags.py"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import poisson

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[3] / "data" / "raw"
P = json.loads((HERE.parents[1] / "wavelet" / "params.json").read_text())
WIN = {"zone [-1, 0.5]": lambda p: (-1.0, 0.5), "protected [p0, p1]": lambda p: tuple(p["protect"]),
       "[-8, 2]": lambda p: (-8.0, 2.0), "mirror [p0-4, p0)": lambda p: (p["protect"][0] - 4, p["protect"][0]),
       "reference [p0-64, p0-4)": lambda p: (p["protect"][0] - 64, p["protect"][0] - 4)}

out = {}
masks = {n: json.loads((RAW / f"{n}-raw_mask.json").read_text()) for n in P}
for thr in (0, 6, 20):
    for wn, wf in WIN.items():
        on = fk = 0
        for n, p in P.items():
            a, b = wf(p)
            t = np.array(p["fakes"])[:, None]
            for ifo in ("H1", "L1"):
                s = np.array([(f["start"], f["end"]) for f in masks[n][ifo]["flags"] if f["peak_z"] > thr])
                if not len(s):
                    continue
                on += int(np.any((s[:, 1] >= a) & (s[:, 0] <= b)))
                fk += int(np.any((s[None, :, 1] >= t + a) & (s[None, :, 0] <= t + b), 1).sum())
        exp = fk / 300
        out[f"peak_z>{thr} | {wn}"] = {"on_detector_events": on, "expected_from_fakes": exp,
                                       "poisson_p_low": float(poisson.cdf(on, exp))}
        print(f"peak_z>{thr:2d} {wn:26s} on {on:3d}/226 expected {exp:6.1f}  p_low {poisson.cdf(on, exp):.3f}")
(HERE.parent / "flags.json").write_text(json.dumps(out, indent=1))
