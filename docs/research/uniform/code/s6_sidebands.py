"""L1 (and H1) 60 Hz: AM vs PM spectra of the residual relative to the mains model; sideband time behaviour vs
mains state, g(t), low-frequency strain (bilinear witness test)."""
import sys, pickle
import numpy as np
from scipy.signal import welch, csd, butter, sosfiltfilt, decimate
from scipy.stats import spearmanr
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from linebb import baseband1, noise_norm

st = pickle.load(open(SCR + "cache/states.pkl", "rb"))
gz = np.load(SCR + "cache/run_v02.npz")
out = {}
for ifo in ("H1", "L1"):
    tr = st["mains"][ifo]
    t, yr = baseband1(ifo, "res", 60.0)
    _, ym = baseband1(ifo, "mains", 60.0)
    ph = np.exp(-1j * tr.phase_at(t)); yr *= ph; ym *= ph
    good = (np.abs(t - TC) > 30) & (t > 64) & (t < t[-1] - 64)
    u = yr * np.conj(ym) / np.abs(ym)                  # residual, rotated into the model's frame
    nn = noise_norm(ifo, 60.0)
    a, p = u.real / nn, u.imag / nn                    # AM (in-phase) and PM (quadrature) parts, noise units
    seg = slice(np.flatnonzero(good)[0], np.flatnonzero(good)[-1])   # contiguous; merger gap filled by zeros is
    ag = np.where(good, a, 0); pg = np.where(good, p, 0)              # negligible (60 s of 3700)
    nu, Sa = welch(ag[seg], fs=1, nperseg=512); _, Sp = welch(pg[seg], fs=1, nperseg=512)
    off = (nu > 0.4)
    Sa /= np.median(Sa[off]); Sp /= np.median(Sp[off])
    k = (nu > 0.17) & (nu < 0.26)
    k0 = (nu > 0.003) & (nu < 0.06)
    # coherence AM vs PM at the sideband
    _, Cap = csd(ag[seg], pg[seg], fs=1, nperseg=512); _, Saa = welch(ag[seg], fs=1, nperseg=512); _, Spp = welch(pg[seg], fs=1, nperseg=512)
    coh = np.abs(Cap) ** 2 / (Saa * Spp)
    print(f"{ifo} 60 Hz residual vs model: AM excess(0.17-0.26) {np.mean(Sa[k]-1):.2f}, PM {np.mean(Sp[k]-1):.2f};"
          f" slow (3-60 mHz) AM {np.mean(Sa[k0]-1):.2f} PM {np.mean(Sp[k0]-1):.2f}; |coh| AM-PM at sb {np.mean(coh[k]):.3f}"
          f" (null ~{1/ (len(ag[seg])/256):.3f}); model |a| {np.median(np.abs(ym))/nn:.1f} noise units")
    out[ifo] = dict(nu=nu, Sa=Sa, Sp=Sp)
    if ifo != "L1":
        continue
    # sideband complex envelopes from the full residual (not model-relative): lower and upper bands
    _, lo = baseband1(ifo, "res", 59.785, B=0.16); _, hi = baseband1(ifo, "res", 60.215, B=0.16)
    # mirror test: for AM/PM of the carrier, hi(t) ~ conj(lo(t)) x carrier phase^2 -> coherence of hi and conj(lo)
    car = np.exp(1j * np.angle(ym))                    # include the tracked phase: carrier phase in the 60 Hz frame
    # put both bands back into a common frame: lo, hi are relative to 59.785 and 60.215 Hz;
    # the product hi * lo is phase-locked to the carrier^2 (exp(2 i phi)) if the sidebands are modulation
    prod = hi * lo * np.conj(car ** 2) * np.exp(-2j * tr.phase_at(t))
    nb = 64; m = len(t) // nb
    pb = prod[: m * nb].reshape(m, nb)
    gb = good[: m * nb].reshape(m, nb).all(1)
    R = np.abs(pb[gb].mean(1).mean()) / np.mean(np.abs(pb[gb]).mean(1))
    # null: shift hi by 300 s
    prodn = np.roll(hi, 300) * lo * np.conj(car ** 2) * np.exp(-2j * tr.phase_at(t))
    pbn = prodn[: m * nb].reshape(m, nb)
    Rn = np.abs(pbn[gb].mean(1).mean()) / np.mean(np.abs(pbn[gb]).mean(1))
    print(f"L1 sideband phase-lock to carrier^2: R = {R:.3f} (time-shift null {Rn:.3f})")
    # time behaviour: sideband power per 64 s
    sbp = ((np.abs(lo) ** 2 + np.abs(hi) ** 2)[: m * nb].reshape(m, nb).mean(1)) / nn ** 2
    lop = (np.abs(lo) ** 2)[: m * nb].reshape(m, nb).mean(1); hip = (np.abs(hi) ** 2)[: m * nb].reshape(m, nb).mean(1)
    tb = (np.arange(m) + 0.5) * nb
    carA = np.abs(ym[: m * nb]).reshape(m, nb).mean(1)
    dfr = np.interp(tb, tr.t, tr.dfreq)
    g = np.interp(tb, gz["L1_g_t"], gz["L1_g"])
    raw = load("L1", "raw")
    # low-frequency strain: 0.1-0.35 Hz (microseism band) and 1-10 Hz band power per 64 s
    xd = decimate(decimate(decimate(raw, 8, ftype="fir"), 8, ftype="fir"), 8, ftype="fir")   # 8 Hz
    fsd = FS / 512
    sos = butter(4, [0.1, 0.35], btype="band", fs=fsd, output="sos")
    ms = sosfiltfilt(sos, xd)
    msp = (ms[: int(m * nb * fsd)] ** 2).reshape(m, -1).mean(1)
    sos2 = butter(4, [1.0, 3.9], btype="band", fs=fsd, output="sos")
    lf = sosfiltfilt(sos2, xd); lfp = (lf[: int(m * nb * fsd)] ** 2).reshape(m, -1).mean(1)
    rres = load("L1", "res")
    b1 = bandlimit_power = None
    from overtone.dsp import bandlimit
    bp = bandlimit(rres, FS, 10, 20); bpp = (bp[: m * nb * int(FS)] ** 2).reshape(m, -1).mean(1)
    for name, v in (("carrier |a|", carA), ("grid dfreq", dfr), ("g(t)", g), ("strain 0.1-0.35 Hz power", msp),
                    ("strain 1-4 Hz power", lfp), ("residual 10-20 Hz power", bpp), ("lower vs upper sb", None)):
        if v is None:
            r, pv = spearmanr(lop[gb], hip[gb])
        else:
            r, pv = spearmanr(sbp[gb], v[gb])
        print(f"   L1 sideband power (64 s) vs {name}: spearman {r:.3f} p={pv:.1e}")
    print("   sideband power per 64 s: CV", np.std(sbp[gb]) / np.mean(sbp[gb]), " expected for chi2 w/ 2x64x0.16x2 dof",
          1 / np.sqrt(64 * 0.16 * 2))
    # AM coherence with the low-frequency strain at 0.1-0.35 Hz: real AM signal a(t) (1 Hz) vs strain at 1 Hz
    s1 = decimate(xd, 8, ftype="fir")[: len(a)]
    nu2, C = csd(np.where(good, a, 0)[seg], s1[seg], fs=1, nperseg=256)
    _, S11 = welch(np.where(good, a, 0)[seg], fs=1, nperseg=256); _, S22 = welch(s1[seg], fs=1, nperseg=256)
    coh2 = np.abs(C) ** 2 / (S11 * S22)
    _, C3 = csd(np.where(good, p, 0)[seg], s1[seg], fs=1, nperseg=256)
    _, S33 = welch(np.where(good, p, 0)[seg], fs=1, nperseg=256)
    coh3 = np.abs(C3) ** 2 / (S33 * S22)
    kk = (nu2 > 0.15) & (nu2 < 0.28)
    print(f"   coherence(AM, strain) at 0.15-0.28 Hz: mean {coh2[kk].mean():.3f}, max {coh2[kk].max():.3f}; "
          f"(PM, strain) mean {coh3[kk].mean():.3f}; null mean ~ {256/len(a[seg]):.3f}")
    out["sb"] = dict(tb=tb, sbp=sbp, gb=gb, msp=msp, carA=carA, g=g, lop=lop, hip=hip)
np.save(SCR + "cache/s6.npy", out, allow_pickle=True)
