"""The proposed component (patched copy of src/overtone/models/comb in scratch) on the L1 hour: tracked 1.9464 Hz comb
only, vs the sample-domain research fit (ptc both:32:1e-7:4)."""
import numpy as np, time, sys, pickle
from pc import *
assert "combs-phase/work/src" in __import__("overtone").__file__, "run with PYTHONPATH=<scratch>/work/src"
from overtone.models.comb.model import CombComponent
from overtone.core import Segment, Interval
x = partial_residual(); yd = np.load(SCR / "yd.npy"); ud = np.load(SCR / "ud.npy")
fh, Wf = wfilter(N)
def wdec(tm):
    X = np.fft.rfft(tm) * Wf; m = ND // 2 + 1; Xd = X[:m].copy(); Xd[-1] = 0
    return np.fft.irfft(Xd, ND) / Q
comp = CombComponent({"combs": {"L1": (dict(name="1.9464Hz", spacing=1.946428155, offset=0.0, fmax=60.0,
                                              sideband_spacing=0.026525, track_phase=dict(n_phase=32, q=1e-7, knot=4.0)),)}})
seg = Segment(x, FS, T0, "L1", "GW150914", masks=(Interval(GPS - 4, GPS + 1),))
t0 = time.time(); st = comp.fit(seg); t1 = time.time(); tm = comp.template(st, seg); t2 = time.time()
c = st.combs[0]
print(f"fit {t1-t0:.1f} s, template {t2-t1:.1f} s; teeth kept {len(c.k)}; cost fixed {c.track['cost_fixed']:.0f} -> tracked {c.track['cost_tracked']:.0f}"
      f"; hist {c.track['hist']}")
md = wdec(tm)
ref = np.load(SCR / "tmpl_both:32:1e-7:4.npy")
print(f"in-sample whitened gain: component {gain(yd, md, ud):.0f}; research fit {gain(yd, ref, ud):.0f}; "
      f"|comp - research|^2 {Q*np.sum((md-ref)[ud]**2):.0f} vs |research|^2 {Q*np.sum(ref[ud]**2):.0f}")
np.save(SCR / "tmpl_comp.npy", md); pickle.dump(st, open(SCR / "state_comp.pkl", "wb"))
