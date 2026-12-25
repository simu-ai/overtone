"""Check overtone.combine.injection_null's linear update against a full leftover scan of the explicitly injected and
refitted residual (one event, a few injections), and print the cloud's eigenvalues and the on-source projection."""
import sys
import time
import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
sys.path.insert(0, __file__.rsplit("/", 1)[0])

import numpy as np

import runs
from overtone import combine, pipeline

name = sys.argv[1] if len(sys.argv) > 1 else "GW191204_171526"
ncand = int(sys.argv[2]) if len(sys.argv) > 2 else 100
r = runs.load(name)
t = time.time()
out = combine.injection_null(r, n=4, candidates=ncand, verbose=True, debug=True)
print(f"injection_null {time.time() - t:.0f} s; rho2_on {out['rho2_on']:.2f} p_naive {out['p_naive']:.3f}")
print("eig", np.round(out["eig"][:20], 2))
for v in combine.LINEAR:
    print(v, "m", out[f"m_{v}"], "proj_on", round(out[f"proj_on_{v}"], 2), "proj_inj", np.round(out[f"proj_{v}"], 1),
          "rho2", np.round(out[f"rho2_{v}"], 1))
print("own rho2", np.round(out["rho2_own"], 1), "on score run/max/median", round(out["on_score_run"], 1),
      round(out["on_score_max"], 1), round(out["on_score_median"], 1))
ia, ib = out["ia_ib"]
for v in ("lin", "amp"):
    for j in range(2):
        res = {}
        for ifo in r.event.segments:
            x = r.residual(ifo).copy()
            delta = sum(c * a for c, a in zip(out[f"fit_{v}"][j], out["atoms"][ifo]))
            s0 = ia + out["shifts"][j]
            x[s0:s0 + (ib - ia)] -= delta
            res[ifo] = x
        sc = pipeline._leftover_scan(r, res)
        w = out["windows"][j]
        print(v, j, "linear", round(out[f"rho2_{v}"][j], 3), "full", round(float(sc["netmax"][w]), 3),
              "z_H1", round(out[f"z_{v}_H1"][j], 3), round(float(sc["zmax"]["H1"][w]), 3))
