"""Per harmonic n=1..20: fitted power (dchi2, 64 s knots) with the tracked phase vs nulls:
fixed phase (phi=0), lagged tracked phase (16 circular lags 200..3400 s), offset bands (+-2.5,+-3.5 Hz, tracked phase)."""
import numpy as np, pickle, time
from mh import *
HAR = tuple(range(1, 21)); KS = 64.0
res = {}
for ifo in ["H1", "L1"]:
    t0 = time.time()
    trk = track(ifo)
    x, uf = prepare(other(ifo))
    b = Bands(x, uf, trk, HAR, bw=2.0)
    lags = np.linspace(200, 3400, 16)
    phl = [trk.phase_at((b.t + L) % DUR) for L in lags]
    rows = []
    for i, n in enumerate(HAR):
        z, R = b.Z[i], b.R[i]
        st = lambda zz, ph: dchi2(zz, fit_one(zz, ph, n, b.t, b.span, b.use, KS)[1], R, b.use)
        K2 = 2 * coupling_basis(b.t[:2], b.span, 0, KS).shape[1]
        tr = st(z, b.phi)
        fx = st(z, 0 * b.phi)
        lg = np.array([st(z, p) for p in phl])
        of = np.array([dchi2(nz, fit_one(nz, b.phi, n, b.t, b.span, b.use, KS)[1], R, b.use) for nz in b.noise[i]])
        rows.append(dict(n=n, f=60 * n, K2=K2, tracked=tr, fixed=fx, lag_med=np.median(lg), lag_max=lg.max(),
                         off_med=np.median(of), off_max=of.max(), R=R))
        print(ifo, n, f"K2={K2} tracked {tr:10.1f} fixed {fx:9.1f} lag med/max {np.median(lg):7.1f}/{lg.max():7.1f} off med/max {np.median(of):7.1f}/{of.max():7.1f}", flush=True)
    res[ifo] = rows
    print(ifo, "time", time.time() - t0)
pickle.dump(res, open("s1_signif.pkl", "wb"))
