"""Run the patched mains component on the real hour (data = raw - calibration - signal), time it, burst test."""
import importlib.util, time, pickle, numpy as np
from dataclasses import replace
spec = importlib.util.spec_from_file_location("overtone.models.mains.model_v12", "patch/b/model.py")
import sys
M = importlib.util.module_from_spec(spec); sys.modules[spec.name] = M; spec.loader.exec_module(M)
from overtone.data import load_event
from mh import *
ev = load_event("GW150914")
comp = M.MainsComponent()
res = {}
for ifo in ["H1", "L1"]:
    seg = replace(ev.segments[ifo], data=other(ifo))
    t0 = time.time(); st = comp.fit(seg); t1 = time.time(); T = comp.template(st, seg); t2 = time.time()
    print(f"{ifo}: fit {t1-t0:.1f}s  template {t2-t1:.1f}s; extra kept:",
          [(h.n, h.order if h.knot_spacing is None else int(h.knot_spacing), f"{h.p_value:.1e}", round(h.cv_gain, 1), f"{h.fixed_amp:.1e}") for h in st.params["extra"]], flush=True)
    # baseline timing of the extra part alone
    x, use = comp._prepare(seg); t3 = time.time(); comp._fit_extra(st, x, seg.fs, comp._ifo_settings(ifo)); print(f"   _fit_extra alone {time.time()-t3:.1f}s")
    np.save(f"T_v12_{ifo}.npy", T)
    t4 = time.time(); st.template(seg.times); print(f"   v1.1-style template (n=1..3) {time.time()-t4:.1f}s")
    # signal-safety: hard-edged burst inside the protected window
    d = seg.data.copy(); tt = np.arange(seg.n) / FS
    w = (tt >= TM - 4) & (tt < TM + 1)
    rng = np.random.default_rng(5)
    d[w] += 1e-19 * rng.standard_normal(w.sum()) + 1e-19 * np.cos(2 * np.pi * 300.4 * tt[w])
    st_b = comp.fit(replace(seg, data=d)); T_b = comp.template(st_b, seg)
    print(f"   burst test: max|dT| {np.max(np.abs(T_b - T)):.3e} (template rms {np.std(T):.3e}); same extra set: "
          f"{[h.n for h in st_b.params['extra']] == [h.n for h in st.params['extra']]}")
    res[ifo] = st
pickle.dump(res, open("p_states.pkl", "wb"))
