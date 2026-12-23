"""Spacing check: tracked fit with the block-phase spacing 1.946428177 Hz vs the setting 1.946428155 Hz."""
import numpy as np
from pc import *
import ptc
yd = np.load(SCR / "yd.npy"); ud = np.load(SCR / "ud.npy"); S2 = float(np.var(yd[ud & (TD > 100) & (TD < 3700)]))
for sp_ in (1.946428155, 1.946428177):
    for kw in (dict(), dict(nb=32, f_mod=SB, q=1e-7, ds=4.0)):
        st = ptc.fit(yd, ud, TD, 2 * np.pi * np.arange(8, 31) * sp_, sigma2=S2, **kw)
        print(f"spacing {sp_:.9f} {'tracked' if kw else 'fixed  '}: in-sample gain {gain(yd, ptc.template(st, TD), ud):.0f}; "
              f"tau_s end-to-end slope {(1e3*(st.tau_s[-5]-st.tau_s[4])/(st.ds*(len(st.tau_s)-9)) if len(st.tau_s) else 0):.4f} ms/s", flush=True)
