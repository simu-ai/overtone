"""Cache raw / residual / per-component templates of the GW150914 smart-filters snapshot (band59 study)."""
import numpy as np
from overtone.core import Decomposition
from overtone.data import load_event
SCR = "/private/tmp/claude-501/s/888114121113/scratchpad/band59/"
dec = Decomposition.load(SCR + "GW150914_smart_filters.pkl")
print(type(dec), list(dec.templates.keys()))
out = {}
for ifo in ("H1", "L1"):
    out[f"{ifo}_res"] = np.asarray(dec.residual(ifo))
    for k in dec.templates:
        out[f"{ifo}_{k}"] = np.asarray(dec.templates[k][ifo])
ev = load_event("GW150914")
print(type(ev), [a for a in dir(ev) if not a.startswith("_")])
for ifo in ("H1", "L1"):
    try:
        out[f"{ifo}_raw"] = np.asarray(ev.strain[ifo])
    except Exception as e:
        print("raw", e)
np.savez(SCR + "cache.npz", **out)
for k, v in out.items(): print(k, v.shape, v.dtype)
st = dec.states.get("mains", {})
print({i: (list(s.params.keys()) if hasattr(s, "params") else type(s)) for i, s in st.items()})
