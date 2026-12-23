"""Dump residuals, known noise, signal and protected mask of the frozen v1.3 run to npz."""
import sys, numpy as np
from overtone.core import Decomposition
dec = Decomposition.load(sys.argv[1])
ev = dec.event
out = {}
for ifo in ("H1", "L1"):
    s = ev.segments[ifo]
    out[f"res_{ifo}"] = dec.residual(ifo).astype(np.float64)
    out[f"sig_{ifo}"] = dec.signal(ifo)
    out[f"mask_{ifo}"] = s.fit_mask()
    out[f"t0_{ifo}"] = s.t0; out["fs"] = s.fs
out["gps"] = ev.gps
print({k: (v.shape if hasattr(v, 'shape') else v) for k, v in out.items()})
print([c.name for c in dec.components])
np.savez(sys.argv[2], **out)
