"""Per-tooth line ratio (64 s Welch PSD / 4 Hz running-median continuum) before and after the prototype, per comb."""
import numpy as np, pickle, sys
from scipy.ndimage import median_filter
from cl import *
import overtone.models as om; om.__path__.append("/Users/thijs/Projects/overtone/docs/research/combs/code")
for ifo in ("H1", "L1"):
    r = pickle.load(open(SCR / f"proto_psd_{ifo}.pkl", "rb")); st = pickle.load(open(SCR / f"proto_state_{ifo}.pkl", "rb"))
    f, P0, P1 = r["f"], r["P0"], r["P1"]; C = median_filter(P0, size=257, mode="nearest")
    for c in st.combs:
        if not len(c.k): continue
        fk = c.k * c.spacing + c.offset; i = np.rint(fk * 64).astype(int)
        r0 = np.max([P0[i + d] for d in (-1, 0, 1)], 0) / C[i]; r1 = np.max([P1[i + d] for d in (-1, 0, 1)], 0) / C[i]
        print(f"{ifo} {c.name:14s} teeth {len(i):4d}: ratio>2 {np.sum(r0>2):3d} -> {np.sum(r1>2):3d}; median {np.median(r0):.2f} -> {np.median(r1):.2f}; "
              f"max {r0.max():.1f} -> {r1.max():.1f}; excess sum(ratio-1)+ {np.sum(np.clip(r0-1,0,None)):.0f} -> {np.sum(np.clip(r1-1,0,None)):.0f}")
    if ifo == "H1":
        i = int(256 * 64); print("H1 256 Hz bin ratio", round(P0[i] / C[i], 1), "->", round(P1[i] / C[i], 2),
                                 "; 250-262 Hz mean ratio", round(np.mean(P0[250*64:262*64] / C[250*64:262*64]), 3), "->", round(np.mean(P1[250*64:262*64] / C[250*64:262*64]), 3))
