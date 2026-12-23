"""Cache the frozen snapshot's arrays (raw, templates per component) per detector."""
import time, numpy as np
from overtone.core import Decomposition
SCR = "/private/tmp/claude-501/s/888114121113/scratchpad/"
t = time.time()
dec = Decomposition.load(SCR + "run_v13.pkl")
print("load", time.time() - t)
print([ (c.name, c.version, c.kind) for c in dec.components])
for h in dec.history: print(h.index, round(h.seconds,1), {k: {i: round(v,4) for i,v in d.items()} for k,d in h.changes.items()})
ev = dec.event
print(ev.name, ev.gps, {i: (s.t0, s.n, s.fs, s.masks) for i, s in ev.segments.items()})
for ifo, seg in ev.segments.items():
    d = {"raw": seg.data, "t0": seg.t0, "fs": seg.fs}
    for c in dec.components: d[c.name] = dec.templates[c.name][ifo]
    np.savez(SCR + f"ringdown/arr_{ifo}.npz", **d)
print({c.name: c.settings for c in dec.components if c.name != "signal"})
st = dec.states["signal"]["H1"]; print("signal", st.m1, st.m2, abs(st.snr), st.t_peak)
st = dec.states["signal"]["L1"]; print("signal", st.m1, st.m2, abs(st.snr), st.t_peak)
