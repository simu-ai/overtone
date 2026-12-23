"""Signal safety on the real hour: the proposed component (resonance/model.py) on the H1 residual with a
GW150914-like 36+36 chirp injected at the merger time (SNR ~ 24), and with a hard-edged x1000 burst.
1. protected fits with/without chirp and with/without burst must be bit-identical (states and template);
2. the template inside the window is the smoother's prediction: its posterior std, and the matched-filter SNR
   error it can add to the chirp (and how much SNR the unsubtracted line would add);
3. counterfactual: the window NOT protected - how much of the chirp the fit absorbs.
Also times the component on the hour."""
import time, pickle
import numpy as np
from pycbc.waveform import get_td_waveform
from scipy.signal import welch
from r2common import *
from overtone.core import Interval, Segment
from resonance.model import ResonanceComponent

BANDS = {"H1": ((27.25, 27.89, "L"), (28.06, 28.36, "C"), (40.65, 41.21, "L"))}


def chirp(n, snr, P_f, f_P):
    hp, _ = get_td_waveform(approximant="IMRPhenomD", mass1=36, mass2=36, delta_t=1 / FS, f_lower=15.0,
                            distance=1.0)
    h = hp.numpy()
    i_peak = int(np.argmax(np.abs(h)))
    x = np.zeros(n)
    i0 = int(round(TC * FS)) - i_peak
    x[i0:i0 + len(h)] = h
    H = np.fft.rfft(x) / FS
    f = np.fft.rfftfreq(n, 1 / FS)
    P = np.interp(f, f_P, P_f)
    k = (f >= 15) & (f <= 1000)
    rho = np.sqrt(4 * np.sum(np.abs(H[k]) ** 2 / P[k]) * (f[1] - f[0]))
    return x * snr / rho, (i0, i0 + len(h))


def inner(a, b, P_f, f_P, n):
    A, B = np.fft.rfft(a) / FS, np.fft.rfft(b) / FS
    f = np.fft.rfftfreq(n, 1 / FS)
    P = np.interp(f, f_P, P_f)
    k = (f >= 15) & (f <= 1000)
    return 4 * np.real(np.sum(A[k] * np.conj(B[k]) / P[k])) * (f[1] - f[0])


if __name__ == "__main__":
    ifo = "H1"
    x = load(ifo, "res")
    n = len(x)
    fP, PP = welch(x, fs=FS, nperseg=int(16 * FS), average="median")
    h, (i0, i1) = chirp(n, 24.0, PP, fP)
    print("chirp support", i0 / FS - TC, i1 / FS - TC, "s from merger; window", PROT[0] - TC, PROT[1] - TC)
    mask = (Interval(T0 + PROT[0], T0 + PROT[1]),)
    comp = ResonanceComponent({"bands": BANDS, "gain_aware": False})
    burst = np.zeros(n)
    t = np.arange(n) / FS
    burst[(t >= PROT[0] + 1) & (t < PROT[0] + 3)] = 1000 * np.std(x)
    out = {}
    inw = (t >= PROT[0]) & (t < PROT[1])
    hw = h * inw                               # the chirp cut hard to the protected window
    hh_all = inner(h, h, PP, fP, n)
    print(f"fraction of the chirp's SNR^2 outside the window: {1 - inner(hw, hw, PP, fP, n) / hh_all:.2e}")
    runs = {"plain": x, "chirp": x + h, "chirp_win": x + hw, "burst": x + burst, "chirp_win+burst": x + hw + burst}
    for name, data in runs.items():
        seg = Segment(data, FS, T0, ifo, "GW150914", masks=mask)
        t0 = time.time()
        st = comp.fit(seg)
        tp = comp.template(st, seg)
        out[name] = (st, tp, time.time() - t0)
        print(name, f"fit+template {time.time() - t0:.1f} s", flush=True)
    st0, tp0, _ = out["plain"]
    for name in ("chirp", "chirp_win", "burst", "chirp_win+burst"):
        st, tp, _ = out[name]
        same = all(np.array_equal(a.envelope, b.envelope) and np.array_equal(a.fit.nu, b.fit.nu)
                   and np.array_equal(a.fit.gamma, b.fit.gamma) and np.array_equal(a.fit.power, b.fit.power)
                   and a.fit.R == b.fit.R for a, b in zip(st0.bands, st.bands))
        print(name, "states bit-identical:", same, " template bit-identical:", np.array_equal(tp, tp0),
              " max |dtemplate| / template rms:", np.max(np.abs(tp - tp0)) / np.std(tp0))
    # --- window: prediction uncertainty and SNR effects
    win = (t >= PROT[0]) & (t < PROT[1])
    hh = inner(h, h, PP, fP, n)
    rows = []
    for b in st0.bands:
        te = np.arange(len(b.envelope)) / b.fsd
        k = (te >= PROT[0]) & (te < PROT[1])
        sd = np.sqrt(np.mean(b.variance[k])) * b.scale       # posterior std of the envelope in the window
        amp = np.sqrt(np.mean(np.abs(b.envelope[k]) ** 2)) * b.scale
        fc = b.j0 / T
        # matched-filter SNR change from an envelope error da (constant over the 5 s window): Re[da c] / |h|,
        # c = <e^{2 pi i fc t} 1_win, h> per unit complex amplitude
        cr = inner(np.cos(2 * np.pi * fc * t) * win, h, PP, fP, n)
        ci = inner(-np.sin(2 * np.pi * fc * t) * win, h, PP, fP, n)
        c = np.hypot(cr, ci) / np.sqrt(hh)
        rows.append((fc, amp, sd, c * sd / np.sqrt(2), c * amp))
        print(f"band {fc:7.3f}: envelope rms in window {amp:.3e}, posterior std {sd:.3e} ({sd / amp:.2%});"
              f" SNR error std from the prediction {c * sd / np.sqrt(2):.4f}; line's own SNR contamination if not"
              f" subtracted ~{c * amp:.3f} (of SNR 24)")
    tw = tp0 * win
    print("window template overlap with the chirp: <tpl_win, h>/|h| =", inner(tw, h, PP, fP, n) / np.sqrt(hh))
    # --- counterfactual: no protection
    cu = {}
    for name in ("plain", "chirp"):
        seg = Segment(runs[name], FS, T0, ifo, "GW150914", masks=())
        st = comp.fit(seg)
        cu[name] = comp.template(st, seg)
    d = cu["chirp"] - cu["plain"]
    print("UNPROTECTED: chirp absorbed by the template: <dtpl, h>/<h, h> =", inner(d, h, PP, fP, n) / hh,
          " (fraction of SNR^2 in 40.6-41.2 Hz: ", end="")
    H = np.fft.rfft(h) / FS; f = np.fft.rfftfreq(n, 1 / FS); P = np.interp(f, fP, PP)
    kk = (f >= 15) & (f <= 1000)
    for lo, hi, _ in BANDS[ifo]:
        kb = (f >= lo) & (f < hi)
        print(f"{lo}-{hi}: {np.sum(np.abs(H[kb]) ** 2 / P[kb]) / np.sum(np.abs(H[kk]) ** 2 / P[kk]):.4f}", end="; ")
    print(")")
    pickle.dump(dict(rows=rows, tp0=tp0, st0=st0, h=h, win=(PROT[0], PROT[1]), du=d, timing={k: v[2] for k, v in out.items()}),
                open(SCR + "cache/inject.pkl", "wb"))
