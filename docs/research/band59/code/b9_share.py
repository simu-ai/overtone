"""How much of the L1 band excess is (i) carrier-locked (symmetric AM/PM-type) modulation, (ii) linearly predictable
from low-frequency strain times the carrier?  16 s Hann frames, 50 % overlap (0.0625 Hz).
(i)  P_mod(nu) = |<lo hi e^{-2i phi}>| - bias,  bias = mean of the same with frame-shifted phase (40 shifts)
(ii) P_lf(nu)  = coh^2(lo e^{-i phi}, X_lf(nu)) * P_lo  (and hi with conj), minus the shifted-null coh^2.
Floor = log-linear fit of the fine PSD over 52-57 and 61.5-63.5 Hz (b4)."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
sec = 16.0; n = int(sec * FS); step = n // 2; w = np.hanning(n); norm = 2.0 / (FS * np.sum(w ** 2))
fits = np.load(SCR + "fits.npz"); pfl = fits["floor"]
rng = np.random.default_rng(5)
for ifo in ("L1", "H1"):
    if ifo == "H1":
        z = np.load(SCR + "fine_psd.npz"); f = z["f"]; a = z["H1_res_med"]
        m = ((f >= 52) & (f < 57)) | ((f >= 61.5) & (f < 63.5)); pfl = np.polyfit(f[m], np.log(a[m]), 1)
    st = np.arange(0, int(3840 * FS) - n + 1, step); t = (st + n / 2) / FS; st = st[good(t, sec / 2)]
    xr = load(ifo, "raw"); xs = load(ifo, "res")
    fr = np.fft.rfftfreq(n, 1 / FS); i60 = int(round(60 / fr[1])); K = np.arange(4, 49)  # 0.25..3 Hz
    Xr = np.array([np.fft.rfft(xr[s:s + n] * w)[:i60 + 60] for s in st]); Xs = np.array([np.fft.rfft(xs[s:s + n] * w)[:i60 + 60] for s in st])
    e1 = np.exp(-1j * np.angle(Xr[:, i60])); e2 = e1 ** 2; sh = rng.integers(20, len(st) - 20, 40)
    tot_lo = tot_mod = tot_lf = tot_hi = tot_hmod = 0
    rows = []
    for k in K:
        lo = Xs[:, i60 - k]; hi = Xs[:, i60 + k]; lf = Xr[:, k]
        Plo = np.mean(np.abs(lo) ** 2) * norm; Phi = np.mean(np.abs(hi) ** 2) * norm
        Fl = np.exp(np.polyval(pfl, 60 - k * fr[1])); Fh = np.exp(np.polyval(pfl, 60 + k * fr[1]))
        pm = np.abs(np.mean(lo * hi * e2)) * norm; pmb = np.mean([np.abs(np.mean(lo * hi * np.roll(e2, s))) for s in sh]) * norm
        def c2(a_, b_): return np.abs(np.mean(a_ * b_)) ** 2 / (np.mean(np.abs(a_) ** 2) * np.mean(np.abs(b_) ** 2))
        cl = c2(lo * e1, lf); clb = np.mean([c2(lo * e1, np.roll(lf, s)) for s in sh])
        if 57.6 <= 60 - k * fr[1] < 59.7:
            tot_lo += Plo - Fl; tot_mod += max(pm - pmb, 0); tot_lf += max(cl - clb, 0) * Plo
        if 60.3 < 60 + k * fr[1] <= 62.4:
            tot_hi += Phi - Fh; tot_hmod += max(pm - pmb, 0)
        rows.append((k * fr[1], Plo / Fl, Phi / Fh, (pm - pmb) / Fl, cl - clb))
    rows = np.array(rows)
    np.save(SCR + f"share_{ifo}.npy", rows)
    print(f"{ifo}: lower band 57.6-59.7 Hz excess over floor (sum over bins): {tot_lo*fr[1]/np.exp(np.polyval(pfl,58.6)):.3f} floor-Hz")
    print(f"   carrier-locked modulation share of that excess: {tot_mod/tot_lo*100:.1f} %;  low-f strain x carrier (linear) share: {tot_lf/tot_lo*100:.1f} %")
    print(f"   upper side 60.3-62.4 excess {tot_hi*fr[1]/np.exp(np.polyval(pfl,61.4)):.3f} floor-Hz; modulation share {tot_hmod/max(tot_hi,1e-60)*100:.0f} %")
    print("   nu  lo/floor hi/floor  Pmod/floor  coh2_lf-null")
    for r in rows[::2]: print("   %.3f  %.2f  %.2f  %+.3f  %+.4f" % tuple(r))
