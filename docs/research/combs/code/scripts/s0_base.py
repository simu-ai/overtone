"""Build the comb study's input: residual = raw - calibration - signal - mains(v1.2 extras on the saved v1.1 track)."""
import numpy as np, time, warnings
from dataclasses import replace
from overtone.core import Decomposition
from overtone.data import DATA_DIR
from overtone.models.mains.model import MainsComponent
t0=time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    dec = Decomposition.load(DATA_DIR/"runs"/"GW150914_smart_filters.pkl")
print("loaded", time.time()-t0, [c.name+" "+c.version for c in dec.components])
mc = MainsComponent()
for ifo, seg in dec.event.segments.items():
    print(ifo, seg.fs, seg.t0, seg.n, seg.masks)
    st = dec.states["mains"][ifo]
    print(" old extra:", st.params.get("extra"))
    partial = seg.data - dec.templates["calibration"][ifo] - dec.templates["signal"][ifo]
    s2 = seg.with_data(partial)
    x, use = mc._prepare(s2)
    s = mc._ifo_settings(ifo)
    t1=time.time()
    extra = mc._fit_extra(st, x, seg.fs, s)
    print(" extras", [(h.n, h.order, h.knot_spacing) for h in extra], time.time()-t1)
    st2 = replace(st, params={**st.params, "extra": extra})
    tm = mc.template(st2, seg)
    np.save(f"/private/tmp/claude-501/s/888114121113/scratchpad/combs2/raw_{ifo}.npy", seg.data)
    np.save(f"/private/tmp/claude-501/s/888114121113/scratchpad/combs2/mains12_{ifo}.npy", tm)
    np.save(f"/private/tmp/claude-501/s/888114121113/scratchpad/combs2/cal_{ifo}.npy", dec.templates["calibration"][ifo])
    np.save(f"/private/tmp/claude-501/s/888114121113/scratchpad/combs2/sig_{ifo}.npy", dec.templates["signal"][ifo])
    np.save(f"/private/tmp/claude-501/s/888114121113/scratchpad/combs2/res_{ifo}.npy", partial - tm)
    np.save(f"/private/tmp/claude-501/s/888114121113/scratchpad/combs2/use_{ifo}.npy", seg.fit_mask())
print("done", time.time()-t0)
