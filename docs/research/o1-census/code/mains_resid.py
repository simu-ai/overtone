"""Line excess of the mains residual with the GW150914 (default) settings vs the per-hour recalibrated settings."""
import sys, pickle, warnings, numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "/private/tmp/claude-501/s/888114121113/scratchpad/census")
from evcfg import load_event, evdir
from overtone.core import registry
from overtone.dsp import line_excess, bandlimit
ev, ifo = sys.argv[1], sys.argv[2]
d = evdir(ev); cal = pickle.load(open(d / f"mains_cal_{ifo}.pkl", "rb"))
seg = load_event(ev).segments[ifo]
x = seg.data - np.load(d / f"tmpl_calibration_{ifo}.npy")
from dataclasses import replace
s2 = replace(seg, data=x) if hasattr(seg, "__dataclass_fields__") else seg
out = {}
for lab, sets in (("default", None), ("recal", {k: {ifo: v} for k, v in cal["s1"].items()})):
    m = registry.get("mains")()
    if sets:
        m = registry.get("mains")({k: {**m.settings[k], **sets[k]} for k in sets})
    st = m.fit(s2); res = x - m.template(st, s2)
    k = slice(int(8 * seg.fs), seg.n - int(8 * seg.fs)); b = bandlimit(res, seg.fs, 50, 190)[k]
    out[lab] = {f0: (line_excess(res, seg.fs, f0), line_excess(b, seg.fs, f0) if f0 < 190 else np.nan) for f0 in (60., 120., 180., 300.)}
    out[lab]["loglik"] = st.loglik
    print(ev, ifo, lab, {k: (round(v[0], 3), round(v[1], 3)) if isinstance(v, tuple) else round(v, 1) for k, v in out[lab].items()}, flush=True)
pickle.dump(out, open(d / f"mains_resid_{ifo}.pkl", "wb"))
