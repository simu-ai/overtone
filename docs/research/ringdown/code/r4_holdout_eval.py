"""(2) evaluation + (3') realistic case: in the held-out 5 s window (merger + 300 s), compare each line model's
prediction (fit with the window protected) with its in-sample template, in 240-330 Hz, as a fraction of the
residual noise there. Then take the prediction error chunk (8 s around the window centre) and add it to the
variant-b data at all 99 injection times, PSD b (what an analysis would use): does it bias the ringdown fit?"""
import sys, numpy as np
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r3_inject import *
h = np.load(SCR + "holdout.npz"); TM = float(h["tm"]); i0 = int(h["i0"])
sos = butter(8, [240, 330], "bandpass", fs=FS, output="sos")
bp = lambda x: sosfiltfilt(sos, x)
for ifo in ("H1", "L1"):
    z = np.load(SCR + f"arr_{ifo}.npz"); t0 = float(z["t0"])
    j = int((TM - t0) * FS) - i0                       # window centre in the stored chunk (merger-like time)
    W = slice(j - int(4 * FS), j + int(1 * FS))
    res = (z["raw"] - sum(z[c] for c in ("response", "mains", "calibration", "comb", "resonance", "signal")))[i0:i0 + len(h[f"comb_ho_{ifo}"])]
    Pn = np.mean(bp(res)[W] ** 2)
    print(f"{ifo}: residual power 240-330 Hz in the window = 1")
    err_tot = 0
    for c in ("calibration", "comb", "mains", "resonance"):
        ref = h[f"{c}_in_{ifo}"] if c == "resonance" else h[f"{c}_full_{ifo}"]
        ho = h[f"{c}_ho_{ifo}"]
        e = ref - ho; err_tot = err_tot + e
        print(f"  {c:12s} line power {np.mean(bp(ref)[W]**2)/Pn:9.3e}   prediction error {np.mean(bp(e)[W]**2)/Pn:9.3e}"
              f"   (error/line {np.mean(bp(e)[W]**2)/max(np.mean(bp(ref)[W]**2),1e-300):.2e})")
    print(f"  all          prediction error {np.mean(bp(err_tot)[W]**2)/Pn:.3e} of the noise")
    # realistic case: data b + prediction error (window chunk), PSD b
    E = err_tot[j - int(OFF * FS): j - int(OFF * FS) + NL]
    E = E[: NL] if len(E) >= NL else np.pad(E, (0, NL - len(E)))
    base = z["raw"] - z["signal"] - sum(z[c] for c in ("response", "mains", "calibration", "comb", "resonance"))
    f_, P_ = welch(base, fs=FS, nperseg=int(4 * FS), average="median"); S = np.interp(fr[K], f_, P_)
    b1, _ = basis(F0, TAU0); A0 = 8.0 / np.sqrt(ip(b1, b1, S))
    inj = A0 * np.where(on, np.exp(-np.clip(tr, 0, None) / TAU0), 0) * np.cos(2 * np.pi * F0 * tr)
    Hinj = np.fft.rfft(WIN * inj)[K] / FS; HE = np.fft.rfft(WIN * E)[K] / FS
    print(f"  prediction error alone: whitened SNR^2 of it in 20-1000 Hz over 8 s = {ip(HE, HE, S):.3f}; "
          f"overlap with the ringdown <E,h>/|h| = {ip(HE, Hinj, S)/np.sqrt(ip(Hinj, Hinj, S)):+.3f}")
    starts = np.arange(64, 3840 - 64, 37.3); starts = starts[np.abs(starts - 2566.43) > 20]
    R = []
    for s in starts:
        k0 = int((s - OFF) * FS)
        D = np.fft.rfft(WIN * base[k0:k0 + NL])[K] / FS + Hinj
        R.append(np.r_[fit(D, S), fit(D + HE, S)])
    R = np.array(R)
    for q, lab, sc in ((0, "f", 1), (1, "tau", 1), (2, "A", 1 / A0)):
        d = (R[:, 3 + q] - R[:, q]) * sc; ref = np.std(R[:, q] * sc)
        print(f"  +prediction error, {lab:3s}: paired shift mean {np.mean(d):+.4f} sd {np.std(d):.4f} "
              f"(in stat sd: {np.mean(d)/ref:+.3f} / {np.std(d)/ref:.3f})")
