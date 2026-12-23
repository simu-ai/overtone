import numpy as np, time, pickle, sys
from pc import *
import ptc
yd = np.load(SCR / "yd.npy"); ud = np.load(SCR / "ud.npy")
w = 2 * np.pi * np.arange(8, 31) * D0
s2 = 1.0 / Q
for kw in [dict(), dict(nb=32, f_mod=SB), dict(q=1e-7, ds=4.0), dict(nb=32, f_mod=SB, q=1e-7, ds=4.0)]:
    t0 = time.time()
    st = ptc.fit(yd, ud, TD, w, sigma2=s2, verbose=True, **kw)
    m = ptc.template(st, TD)
    print(kw, f"time {time.time()-t0:.1f} s; in-sample gain {gain(yd, m, ud):.0f}; teeth kept {(np.abs(st.a)>0).sum()}; "
          f"tau_p range {1e3*st.tau_p.min() if len(st.tau_p) else 0:.1f}..{1e3*st.tau_p.max() if len(st.tau_p) else 0:.1f} ms; tau_s rms {1e3*np.std(st.tau_s) if len(st.tau_s) else 0:.2f} ms", flush=True)
