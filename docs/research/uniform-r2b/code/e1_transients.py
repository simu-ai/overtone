"""Part 2e: the loud 4 s columns in L1 60-300 Hz. Find them (6 sigma on the line-masked band mean of 4 s cells after
the time-varying PSD), characterise each at 0.125 s x 8 Hz resolution (duration, band, peak frequency, energy),
check H1 at the same times, and test what gating them changes: U2 / Lomax of L1 60-300 Hz and the mains fit."""
import pickle
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r2b import *  # noqa
from d1_tvpsd import analyse, fit_lomax, u2

if __name__ == "__main__":
    z = np.load(SCR + "cache/tvpsd_L1.npz")
    f, t, Z, G, line = z["f"], z["t"], z["Z"], z["G"], z["line"]
    Zt = Z / np.exp(G)
    k = (f >= 60) & (f < 300) & ~line
    col = Zt[:, k].mean(1)
    thr = 1 + 6 * np.sqrt(2.0 / k.sum())
    hits = np.flatnonzero((col > thr) & (np.abs(t - TC) > 4))
    print(f"L1 60-300 Hz: {len(hits)} columns > 6 sigma (threshold {thr:.3f}) at t =", [int(t[i]) for i in hits])
    zH = np.load(SCR + "cache/tvpsd_H1.npz")
    ZH = zH["Z"] / np.exp(zH["G"])
    kH = (zH["f"] >= 60) & (zH["f"] < 300) & ~zH["line"]
    colH = ZH[:, kH].mean(1)
    res = get("L1", "res")
    psd = np.load(UNI + "cache/psd_smooth.npz")
    out = []
    for i in hits:
        tc = t[i]
        # fine STFT: 0.125 s Hann windows, hop 0.0625 s, over tc +- 4 s
        m = int(0.125 * FS); hop = m // 2
        s0 = int((tc - 32) * FS)
        seg = res[s0: s0 + int(64 * FS) + m]
        nw = (len(seg) - m) // hop
        w = np.hanning(m); norm = 2.0 / (FS * np.sum(w ** 2))
        ff = np.fft.rfftfreq(m, 1 / FS)
        P = np.array([np.abs(np.fft.rfft(seg[j * hop: j * hop + m] * w)) ** 2 * norm for j in range(nw)])
        P = P / (np.median(P, axis=0) / np.log(2))          # local reference: +-32 s per-bin median
        P = P[int(28 * FS / hop): int(36 * FS / hop)]        # tc +- 4 s
        nw = len(P)
        tt = tc - 4 + (np.arange(nw) * hop + m / 2) / FS
        kb = (ff >= 60) & (ff < 300)
        e_t = P[:, (ff >= 60) & (ff < 300)].mean(1)          # time profile 60-300 Hz
        on = e_t > 1 + 5 * np.sqrt(1.0 / ((ff >= 60) & (ff < 300)).sum())
        sm = np.convolve(e_t - 1, np.ones(8) / 8, "same")                 # 0.5 s smoothing
        dur = np.sum(sm > 0.5 * sm.max()) * hop / FS                       # FWHM-like duration of the excess
        tpk = tt[np.argmax(e_t)]
        jj = np.argmax(e_t)
        spec = P[max(0, jj - 2): jj + 3].mean(0)
        fpk = ff[kb][np.argmax(spec[kb])]
        hi = ff[kb][spec[kb] > 0.5 * spec[kb].max()]
        energy = np.sum((P[:, kb] - 1)) * hop / FS * (ff[1] - ff[0])       # excess, Hz-eq * s (60-300 Hz)
        r = dict(t=round(float(tc), 0), t_peak=round(float(tpk), 2), col_z=round(float(col[i]), 3),
                 H1_col=round(float(colH[i]), 3), dur_s=round(float(dur), 2), f_peak=float(fpk),
                 f_half=(float(hi.min()), float(hi.max())), peak_z=round(float(e_t.max()), 1),
                 excess=round(float(energy), 1))
        out.append(r)
        print(r, flush=True)
    pickle.dump(out, open(SCR + "cache/e1_transients.pkl", "wb"))
    # gating test: zero +-2 s around each hit column (0.5 s fade), recompute U2 / Lomax for L1 60-300
    from overtone.dsp import fade_gaps
    tt = np.arange(len(res)) / FS
    ok = np.ones(len(res), bool)
    for i in hits:
        ok &= ~((tt >= t[i] - 2) & (tt < t[i] + 2))
    rg, _ = fade_gaps(res, ok, FS, 0.5)
    np.save(SCR + "cache/e1_okmask.npy", ok)
    # masked variant: drop the gated columns from the metric instead
    f2, t2, Z2 = f, t, Zt
    keep = np.ones(len(t), bool); keep[hits] = False
    far = (np.abs(t - TC) > 32)
    for band in ((60, 300), (15, 60)):
        kk = (f >= band[0]) & (f < band[1]) & ~line
        a0, d0 = fit_lomax(Zt[far][:, kk].ravel())
        a1, d1 = fit_lomax(Zt[far & keep][:, kk].ravel())
        b0, _ = u2(f, Zt, line, band, far)
        # U2 with the hit columns replaced by their block's median column (keeps the 16-column blocks)
        Zr = Zt.copy(); Zr[hits] = np.median(Zt[far], axis=0)
        b1, _ = u2(f, Zr, line, band, far)
        print(f"L1 {band}: after TV-PSD U2 {b0:.2f} -> hit columns removed {b1:.2f}; Lomax alpha {a0:.1f} -> {a1:.1f}, "
              f"dlnL {d0:.1f} -> {d1:.1f}")

    # does gating them change the mains fit?
    from mainsfit import fit
    ok = np.load(SCR + "cache/e1_okmask.npy")
    x = partial("L1")
    _, _, st0, tp0 = fit("L1", x)
    _, _, st1, tp1 = fit("L1", x, gaps=~ok)
    nn = np.sqrt(np.load(UNI + "cache/psd_smooth.npz")["L1"][np.searchsorted(np.load(UNI + "cache/psd_smooth.npz")["f"], 60)] * FS / 2)
    d = tp1 - tp0
    print(f"mains with the 9 burst columns gated: template change rms {np.std(d):.2e} vs template rms {np.std(tp0):.2e}; "
          f"phase change rms {np.std(st1.phi - st0.phi):.2e} rad")
    for f0 in (60, 120, 180):
        _, b0, g = line_blocks(x - tp0, "L1", f0); _, b1, _ = line_blocks(x - tp1, "L1", f0)
        print(f"   L1 {f0} Hz hour-mean residue {b0[g].mean():.4f} -> {b1[g].mean():.4f} Hz-eq")
