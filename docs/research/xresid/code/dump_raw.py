"""Raw strain and known-noise-removed strain (positive controls) into an npz with the same layout as dump.py."""
import sys, numpy as np
from overtone.core import Decomposition
dec = Decomposition.load(sys.argv[1]); ev = dec.event
d = dict(np.load(sys.argv[2]))
for ifo in ("H1", "L1"):
    d[f"raw_{ifo}"] = ev.segments[ifo].data
    d[f"knr_{ifo}"] = ev.segments[ifo].data - dec.known_noise(ifo)
np.savez(sys.argv[2], **d)
