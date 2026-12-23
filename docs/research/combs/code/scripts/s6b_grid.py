"""Grid-only CV follow-up: lattice (a, b >= 0) restriction combined with significant-and-shrunk teeth; and which
non-lattice significant teeth cost held-out gain (leave-group-out)."""
import numpy as np, pickle, sys, time
from wcv import *
from models import *
from s3_lattice import ab
yw, u = get_white("L1"); cb = Comb("L1_0.1", yw, u)
def nonneg(p):
    m = np.rint(p["f"] * 10).astype(int); out = np.zeros(p["K"], bool)
    for i in np.where(p["ok"])[0]:
        a, b = ab(int(m[i])); out[i] = a >= 0 and b >= 0
    return out
models = {"sig": cb.model("sig"), "lattice_sig": cb.model("sig", extra=nonneg),
          "lattice_sigshrink": cb.model("sigshrink", extra=nonneg), "lattice_shrink": cb.model("shrink", extra=nonneg),
          "nonlattice_sig": cb.model("sig", extra=lambda p: ~nonneg(p))}
for fname, folds in [("cv16", folds_blocks(u)), ("win5", folds_windows(u))]:
    r = cv_multi(yw, folds, models, "sig")
    for mn, (G, sd, dG, dsd) in r.items():
        print(f"  {fname:5s} {mn:18s} held-out gain {G:9.1f} +- {sd:6.1f};  minus 'sig': {dG:+8.1f} +- {dsd:5.1f}", flush=True)
