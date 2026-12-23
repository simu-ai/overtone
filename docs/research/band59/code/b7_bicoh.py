"""Test (b): is the 57.5-59.7 Hz band a modulation of the 60 Hz carrier, or an up-conversion of low-frequency strain?
8 s Hann frames, 50 % overlap (0.125 Hz bins).  Carrier phase phi_k from the raw 60 Hz bin.
  R2(nu)  = |<X(60+nu) X(60-nu) e^{-2i phi}>| / sqrt(<|X+|^2><|X-|^2>)  (any real AM/PM of the carrier -> phase-locked pair)
  Blo(nu) = |<X(60-nu) X_lf(nu) e^{-i phi}>| / sqrt(...)               (y = carrier x m(t):  lower sideband = conj M)
  Bhi(nu) = |<X(60+nu) conj X_lf(nu) e^{-i phi}>| / sqrt(...)
  Bp(nu)  = |<X(60-nu) X_lf(nu)>| / sqrt(...)  (carrier-free: generic bilinear with a fixed-phase 60 Hz pump is covered by
             the above; this one is the plain bicoherence-like product without phase reference, as a control)
Null: the same with the reference (phi, or X_lf) taken from frames shifted by >= 40 frames (40 random shifts)."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
sec = 8.0; n = int(sec * FS); step = n // 2
def frames(x):
    w = np.hanning(n); st = np.arange(0, len(x) - n + 1, step)
    t = (st + n / 2) / FS; keep = good(t, sec / 2)
    F = np.array([np.fft.rfft(x[s:s + n] * w) for s in st[keep]]); return F
fr = np.fft.rfftfreq(n, 1 / FS); i60 = int(round(60 / (fr[1] - fr[0])))
NU = np.arange(2, 25)  # 0.25 .. 3.0 Hz
rng = np.random.default_rng(3)
def coh(a, b): return np.abs(np.mean(a * b)) / np.sqrt(np.mean(np.abs(a) ** 2) * np.mean(np.abs(b) ** 2))
out = {"nu": NU * fr[1]}
for ifo in ("L1", "H1"):
    Fr = frames(load(ifo, "raw")); Fs = frames(load(ifo, "res"))
    ph = np.angle(Fr[:, i60]); e1 = np.exp(-1j * ph); e2 = e1 ** 2
    K = len(ph); shifts = rng.integers(40, K - 40, 40)
    print(f"\n{ifo}: {K} frames.  nu  |  R2 (null95)  |  Blo (null95)  Bhi (null95) | Bp (null95)   [lower/upper power ratio]")
    res = []
    for k in NU:
        lo = Fs[:, i60 - k]; hi = Fs[:, i60 + k]; lf = Fr[:, k]
        R2 = coh(lo * hi, e2); R2n = np.quantile([coh(lo * hi, np.roll(e2, s)) for s in shifts], .95)
        Bl = coh(lo * lf, e1); Bln = np.quantile([coh(lo * np.roll(lf, s), e1) for s in shifts], .95)
        Bh = coh(hi * np.conj(lf), e1); Bhn = np.quantile([coh(hi * np.conj(np.roll(lf, s)), e1) for s in shifts], .95)
        Bp = coh(lo, lf); Bpn = np.quantile([coh(lo, np.roll(lf, s)) for s in shifts], .95)
        pr = np.mean(np.abs(lo) ** 2) / np.mean(np.abs(hi) ** 2)
        res.append([k * fr[1], R2, R2n, Bl, Bln, Bh, Bhn, Bp, Bpn, pr])
        print(f"  {k*fr[1]:5.3f} | {R2:.3f} ({R2n:.3f}) | {Bl:.3f} ({Bln:.3f})  {Bh:.3f} ({Bhn:.3f}) | {Bp:.3f} ({Bpn:.3f})  [{pr:.2f}]")
    out[ifo] = np.array(res)
np.savez(SCR + "bicoh.npz", **out)
