"""Decomposition (mains v1.2 + calibration + signal) on one O1 event; saves templates/states into ev/<EVENT>/."""
import sys, time, pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, "/private/tmp/claude-501/s/888114121113/scratchpad/census")
from evcfg import EV, load_event, evdir
from overtone.core import refine, registry
from overtone.dsp import bandlimit, line_excess
ev = sys.argv[1]; with_signal = "--nosignal" not in sys.argv
d = evdir(ev); e = EV[ev]
event = load_event(ev)
comps = [registry.get("mains")(), registry.get("calibration")({"gain_aware": False})]
if with_signal:
    comps.append(registry.get("signal")({"mass_grid": e["mass_grid"]}))
fit_seconds = {c.name: [] for c in comps}
for c in comps:
    def timed(evt, previous=None, _fit=c.fit_event, _name=c.name):
        t = time.perf_counter(); out = _fit(evt, previous); fit_seconds[_name].append(time.perf_counter() - t); return out
    c.fit_event = timed
t = time.perf_counter()
dec = refine(event, comps, max_passes=4,
             callback=lambda r: print(f"pass {r.index}: {r.seconds:5.1f} s  " + "  ".join(
                 f"{c}: " + "/".join(f"{v:.1e}" for v in ch.values()) for c, ch in r.changes.items()), flush=True))
total = time.perf_counter() - t
print(f"{ev}: total {total:.0f} s, converged {dec.converged}, passes {len(dec.history)}")
rows = []
for ifo, seg in event.segments.items():
    raw, res = seg.data, dec.residual(ifo)
    np.save(d / f"{ifo}.npy", raw)
    for name in dec.templates:
        np.save(d / f"tmpl_{name}_{ifo}.npy", dec.templates[name][ifo])
    k = slice(int(8 * seg.fs), seg.n - int(8 * seg.fs))
    b_raw, b_res = (bandlimit(x, seg.fs, 50, 190)[k] for x in (raw, res))
    for n in (1, 2, 3):
        f0 = 60.0 * n
        rows.append(dict(ifo=ifo, component="mains", f=f0, raw=line_excess(raw, seg.fs, f0), residual=line_excess(res, seg.fs, f0),
                         raw_bl=line_excess(b_raw, seg.fs, f0), residual_bl=line_excess(b_res, seg.fs, f0)))
    st = dec.states["mains"][ifo]
    for h in st.params.get("extra", []):
        f0 = 60.0 * h.n
        rows.append(dict(ifo=ifo, component="mains-extra", f=f0, raw=line_excess(raw, seg.fs, f0), residual=line_excess(res, seg.fs, f0),
                         basis=f"{h.order}/{h.knot_spacing}", p=h.p_value, cv=h.cv_gain, fixed_amp=h.fixed_amp))
    for f, a in dec.states["calibration"][ifo].lines:
        rows.append(dict(ifo=ifo, component="calibration", f=f, raw=line_excess(raw, seg.fs, f), residual=line_excess(res, seg.fs, f), amp=abs(a)))
ex = pd.DataFrame(rows); pd.set_option("display.width", 200); print(ex.round(3).to_string())
sig = {}
if with_signal:
    for ifo, s in dec.states["signal"].items():
        sig[ifo] = dict(m1=s.m1, m2=s.m2, snr=s.snr, t_peak=s.t_peak)
    print(sig)
pickle.dump(dict(excess=ex, fit_seconds=fit_seconds, total=total, converged=dec.converged,
                 history=[(r.index, r.seconds, r.changes) for r in dec.history],
                 mains=dec.states["mains"], calibration=dec.states["calibration"], signal=sig),
            open(d / "dec_summary.pkl", "wb"))
