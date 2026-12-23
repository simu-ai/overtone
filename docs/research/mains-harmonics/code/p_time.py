import importlib.util, sys, time, pickle, numpy as np
from dataclasses import replace
spec = importlib.util.spec_from_file_location("overtone.models.mains.model_v12", "patch/b/model.py")
M = importlib.util.module_from_spec(spec); sys.modules[spec.name] = M; spec.loader.exec_module(M)
from overtone.data import load_event
from mh import *
ev = load_event("GW150914"); comp = M.MainsComponent()
for ifo in ["H1", "L1"]:
    seg = replace(ev.segments[ifo], data=other(ifo))
    t0 = time.time(); st = comp.fit(seg); t1 = time.time(); T = comp.template(st, seg); t2 = time.time()
    st11 = replace(st, params={**st.params, "extra": []}); t3 = time.time(); comp.template(st11, seg); t4 = time.time()
    Told = np.load(f"T_v12_{ifo}.npy")
    print(f"{ifo}: fit {t1-t0:.1f}s template v1.2 {t2-t1:.1f}s (without extras {t4-t3:.1f}s); max|T - previous| / rms {np.max(np.abs(T-Told))/np.std(T):.1e}")
