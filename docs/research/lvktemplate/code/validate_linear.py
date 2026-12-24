"""Check posterior.py's linearity shortcut: full leftover() on r_k = clean - h_k for draw 0 vs the shortcut row."""
import json, sys
sys.path.insert(0, "/Users/thijs/Projects/overtone/docs/research/lvktemplate/code")
import numpy as np
import lvk
from compare import OUT, Shim, prot_of
from overtone.core import Decomposition
from overtone.pipeline import leftover
ev, k = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
dec = Decomposition.load(f"/Users/thijs/Projects/overtone/data/runs/{ev}-generic-spin_smart_filters.pkl")
s, meta = lvk.load(ev)
draws = s[np.random.default_rng(7).choice(len(s), 100, replace=False)]
res = {}
for ifo, seg in dec.event.segments.items():
    h, _ = lvk.strain_on_segment(draws[k], meta["f_ref"], seg, dec.event.gps, prot_of(seg))
    res[ifo] = seg.data - dec.known_noise(ifo) - h
full = leftover(Shim(dec, res))
row = json.load(open(f"{OUT}/{ev}_posterior.json"))["rows"][k + 1]
print(ev, k, "full", {x: round(full[x], 3) for x in ("leftover_rho2", "leftover_z_H1", "leftover_z_L1", "leftover_p")})
print(ev, k, "shortcut", {x: round(row[x], 3) for x in ("rho2", "z_H1", "z_L1", "p")})
