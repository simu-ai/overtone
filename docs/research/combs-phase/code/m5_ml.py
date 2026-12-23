"""Choose the slow-delay random-walk rate q by maximum (Laplace) evidence on the full hour, with and without the
periodic 37.7 s modulation; knot spacing ds = 4 s and 2 s."""
import numpy as np, time, pickle, sys
from pc import *
import ptc
yd = np.load(SCR / "yd.npy"); ud = np.load(SCR / "ud.npy")
w = 2 * np.pi * np.arange(8, 31) * D0
s2 = float(np.var(yd[ud & (TD > 100) & (TD < 3700)]))   # noise variance per decimated sample (comb power negligible)
print("sigma2", s2)
out = {}
for nb in (0, 32):
    for ds in (4.0, 2.0):
        for q in (1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6):
            t0 = time.time()
            st = ptc.fit(yd, ud, TD, w, sigma2=s2, nb=nb, f_mod=SB, q=q, ds=ds, shrink=False)
            ev = ptc.log_evidence_tau_s(st, yd, ud, TD, q, s2)
            m = ptc.template(st, TD)
            out[(nb, ds, q)] = ev
            print(f"nb {nb:2d} ds {ds} q {q:.0e} s^2/s (sd per 4 s {1e3*np.sqrt(4*q):.2f} ms): log evidence {ev:.1f}; "
                  f"in-sample gain {gain(yd, m, ud):.0f}; tau_s rms {1e3*np.std(st.tau_s):.2f} ms ({time.time()-t0:.0f} s)", flush=True)
pickle.dump(out, open(SCR / "ml.pkl", "wb"))
