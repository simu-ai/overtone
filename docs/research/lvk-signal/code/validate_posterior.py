"""posterior_leftover on a generic-spin run with its signal swapped for the LVK max-L (noise kept): timing, and the shortcut vs a
full leftover(residuals=) on a few draws."""
import sys, time, json
import numpy as np
from overtone.core import Decomposition, registry
from overtone.pipeline import leftover, posterior_leftover
ev, N = sys.argv[1], int(sys.argv[2])
dec = Decomposition.load(f"data/runs/{ev}-generic-spin_smart_filters.pkl")
event = dec.event
old = next(x for x in dec.components if x.name == "signal")
ext = registry.get("external_signal")({"event": ev, "window": old.settings["window"]})
clean = {i: s.data - dec.known_noise(i) for i, s in event.segments.items()}
st = ext.fit_event(event.with_data(clean))
comps = [c if c.name != "signal" else ext for c in dec.components]
states = {k: v for k, v in dec.states.items() if k != "signal"}; states["external_signal"] = st
tpl = {k: v for k, v in dec.templates.items() if k != "signal"}
tpl["external_signal"] = {i: ext.template(st[i], s) for i, s in event.segments.items()}
d2 = Decomposition(event, comps, states, tpl)
t = time.time()
pl = posterior_leftover(d2, n=N, arrays=True)
print("posterior s", round(time.time() - t))
rows = pl.pop("rows"); pl.pop("null_rho2")
print(json.dumps(pl))
t = time.time()
print("run full", leftover(d2), round(time.time() - t))
s, meta = ext._samples(event)
for r in rows[:int(sys.argv[3])]:
    res = {}
    for i, seg in event.segments.items():
        h, _ = ext.strain(s[r["sample"]], meta, seg)
        res[i] = clean[i] - h
    full = leftover(d2, residuals=res)
    print("draw", r["sample"], "shortcut", {k: round(r[k], 3) for k in ("rho2", "z_H1", "z_L1", "p", "p_H1", "p_L1")},
          "full", {k: round(full["leftover_" + k], 3) for k in ("rho2", "z_H1", "z_L1", "p", "p_H1", "p_L1")}, flush=True)
