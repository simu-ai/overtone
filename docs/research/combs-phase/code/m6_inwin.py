"""Honest one-window prediction test (as s8c_inwin1.py of the comb study): per fit one extra 5 s protected window
(+ 0.5 s fades), 16 windows (same seed as the comb study); whitened gain in the 4 s interior, predicted (window
held out) vs the full-data fit. Usage: m6_inwin.py SPEC [SPEC ...]
SPEC: proto | proto3 | proto_nosb | comp:nb:q:ds (proposed component) | fixed | slow:q:ds | per:nb | both:nb:q:ds | bothng:nb:q:ds (no gain modulation)
Environment NW: number of windows (default 16; the first 16 are the same for any NW)."""
import numpy as np, pickle, sys, time
from pc import *
import ptc
from overtone.models.comb.model import CombComponent
from overtone.core import Segment, Interval

x = partial_residual()
yd = np.load(SCR / "yd.npy"); ud = np.load(SCR / "ud.npy")
W_ = 2 * np.pi * np.arange(8, 31) * D0
S2 = float(np.var(yd[ud & (TD > 100) & (TD < 3700)]))
fh, Wf = wfilter(N)

def wdec(tm):
    X = np.fft.rfft(tm) * Wf; m = ND // 2 + 1; Xd = X[:m].copy(); Xd[-1] = 0
    return np.fft.irfft(Xd, ND) / Q

import os
NW = int(os.environ.get("NW", 16))
rng = np.random.default_rng(21); WINS = []
while len(WINS) < NW:
    while True:
        s = rng.uniform(20, 3815)
        if abs(s - TM) > 40: break
    WINS.append(s)

def window_data(s):
    p = SCR / f"win_{s:.3f}.npz"
    if p.exists():
        z = np.load(p); return z["y"], z["u"]
    y, u = prep_white_dec(x, (PROT, (s, s + 5)))
    tmp = SCR / f"tmp_{os.getpid()}.npz"; np.savez(tmp, y=y, u=u); os.replace(tmp, p); return y, u

def run(spec, s=None):
    """Returns the whitened decimated template of the model fitted with window s held out (None: full data)."""
    kind, *par = spec.split(":")
    if kind.startswith("proto") or kind == "comp":
        comb = dict(name="1.9464Hz", spacing=1.946428155, offset=0.0, fmax=60.0)
        if kind == "proto":
            comb.update(sideband_spacing=0.026525, sideband_orders=(1, 2, -1, -2))
        if kind == "proto3":                                   # the src default since comb v0.2 integration
            comb.update(sideband_spacing=0.026525, sideband_orders=(1, 2, -1))
        if kind == "comp":                                     # proposed component (PYTHONPATH=<scratch>/work/src)
            assert "combs-phase/work/src" in __import__("overtone").__file__
            comb.update(sideband_spacing=0.026525,
                        track_phase=dict(n_phase=int(par[0]), q=float(par[1]), knot=float(par[2])))
        comp = CombComponent({"combs": {"L1": (comb,)}})
        masks = (Interval(GPS - 4, GPS + 1),) + (() if s is None else (Interval(T0 + s, T0 + s + 5),))
        seg = Segment(x, FS, T0, "L1", "GW150914", masks=masks)
        st = comp.fit(seg)
        return wdec(comp.template(st, seg)), st
    y, u = (yd, ud) if s is None else window_data(s)
    kw = dict(fixed={}, slow=lambda: dict(q=float(par[0]), ds=float(par[1])),
              per=lambda: dict(nb=int(par[0]), f_mod=SB),
              both=lambda: dict(nb=int(par[0]), f_mod=SB, q=float(par[1]), ds=float(par[2])),
              bothng=lambda: dict(nb=int(par[0]), f_mod=SB, q=float(par[1]), ds=float(par[2]), fit_gain=False))[kind]
    kw = kw() if callable(kw) else kw
    st = ptc.fit(y, u, TD, W_, sigma2=S2, **kw)
    return ptc.template(st, TD), st

if __name__ == "__main__":
    if sys.argv[1] == "prep":
        for s in WINS: window_data(s)
        sys.exit()
    for spec in sys.argv[1:]:
        t0 = time.time()
        mf, stf = run(spec)
        np.save(SCR / f"tmpl_{spec}.npy", mf); pickle.dump(stf, open(SCR / f"state_{spec}.pkl", "wb"))
        acc = []; inter = []
        for s in WINS:
            mp, _ = run(spec, s)
            i0, i1 = int((s + 0.5) * FD), int((s + 4.5) * FD); sel = np.zeros(ND, bool); sel[i0:i1] = True
            inter.append((mp[sel], mf[sel]))
            acc.append([gain(yd, mp, sel), gain(yd, mf, sel), Q * np.sum(mf[sel] ** 2), Q * np.sum((mp[sel] - mf[sel]) ** 2)])
        acc = np.array(acc); tot = acc.sum(0)
        print(f"{spec:22s} in-window gain pred {tot[0]:8.1f}  full {tot[1]:8.1f}  power {tot[2]:8.1f}  |pred-full|^2 {tot[3]:7.2f}; "
              f"full-hour in-sample gain {gain(yd, mf, ud):8.1f}  ({time.time()-t0:.0f} s)", flush=True)
        pickle.dump(dict(acc=acc, wins=WINS, inter=inter), open(SCR / f"inwin{NW if NW != 16 else ''}_{spec}.pkl", "wb"))
