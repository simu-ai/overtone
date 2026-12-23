"""Time behaviour of the L1 58.3-59.7 Hz band per 16 s column and its correlation with candidate drivers.
Nulls: circular time shifts (>= 240 s) of the band series (keeps its autocorrelation). Also test (c): histogram of the
tracked grid frequency."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from scipy.stats import spearmanr
from overtone.core import Decomposition
dec = Decomposition.load(SCR + "GW150914_smart_filters.pkl")
z = np.load(SCR + "spec.npz")
f = z["f16"]; t = z["t16"]; g = good(t, 8)
TR = [850, 894, 1050, 1698, 2350, 2366, 3714, 3718, 3766]
out = {"t": t, "g": g}
for ifo in ("L1", "H1"):
    P = z[f"{ifo}_16"].astype(float)
    S = np.median(P[g], 0) / np.log(2)
    Z = P / S
    bm = lambda lo, hi: Z[:, (f >= lo) & (f < hi)].mean(1)
    V = {}
    V["band_core"] = bm(58.3, 59.0); V["band"] = bm(58.3, 59.7)
    V["ctl_above"] = bm(60.5, 62.0); V["ctl_below"] = bm(55.5, 57.0)
    free = (f > 40) & (f < 300)
    V["g"] = np.log(np.median(Z[:, free], 1))
    # mains state
    st = dec.states["mains"][ifo]
    ts = st.t; V["dfreq"] = np.interp(t, ts, st.dfreq)
    V["dfreq_sd"] = np.array([st.dfreq[(ts > a - 8) & (ts < a + 8)].std() for a in t])
    raw = load(ifo, "raw")
    tb, c = baseband(raw, 60.0, 0.5, dec=256)          # 16 Hz
    amp = np.abs(c); ph = np.unwrap(np.angle(c))
    am = amp / np.median(amp) - 1
    V["carrier_amp"] = np.array([amp[(tb > a - 8) & (tb < a + 8)].mean() for a in t])
    # AM/PM power at 0.15-0.3 Hz (the 0.21 Hz modulation) per 16 s
    def bandpow(y, lo, hi):
        Y = np.fft.rfft(y - y.mean()); fr = np.fft.rfftfreq(len(y), tb[1] - tb[0]); Y[(fr < lo) | (fr > hi)] = 0
        yy = np.fft.irfft(Y, len(y)); return np.array([np.mean(yy[(tb > a - 8) & (tb < a + 8)] ** 2) for a in t])
    pmd = ph - np.polyval(np.polyfit(tb, ph, 3), tb)
    V["AM_0.2"] = bandpow(am, 0.15, 0.3); V["PM_0.2"] = bandpow(pmd, 0.15, 0.3)
    V["AM_1-1.7"] = bandpow(am, 1.0, 1.7); V["PM_1-1.7"] = bandpow(pmd, 1.0, 1.7)
    # low-frequency strain band powers
    tl, lf = baseband(raw, 0.0, 12.0, dec=128)   # real low-pass (complex of a real -> ok, take real)
    lf = lf.real
    for lo, hi in ((0.1, 0.3), (0.3, 1.0), (1.0, 3.0), (3.0, 10.0)):
        Y = np.fft.rfft(lf); fr = np.fft.rfftfreq(len(lf), tl[1] - tl[0]); Y[(fr < lo) | (fr > hi)] = 0
        yy = np.fft.irfft(Y, len(lf)); V[f"lf_{lo}-{hi}"] = np.log(np.array([np.mean(yy[(tl > a - 8) & (tl < a + 8)] ** 2) for a in t]))
    V["transient"] = np.array([any(abs(a - x) < 12 for x in TR) for a in t]).astype(float)
    for k, v in V.items(): out[f"{ifo}_{k}"] = v
    rng = np.random.default_rng(1)
    y = V["band_core"]; gi = np.where(g)[0]
    print(f"\n{ifo}: band_core mean {y[g].mean():.2f} sd {y[g].std():.3f}; chi2-only sd expected ~{np.sqrt(1/(((f>=58.3)&(f<59.0)).sum()/1.5)):.3f} (Hann ~1.5 bins/dof)")
    print(f"   lag-1 autocorr band_core {np.corrcoef(y[g][:-1], y[g][1:])[0,1]:+.2f}; ctl_above {np.corrcoef(V['ctl_above'][g][:-1], V['ctl_above'][g][1:])[0,1]:+.2f}")
    for k, v in V.items():
        if k in ("band_core",): continue
        r = spearmanr(y[g], v[g])[0]
        nul = [spearmanr(np.roll(y, s)[g], v[g])[0] for s in rng.integers(15, len(t) - 15, 300)]
        p = np.mean(np.abs(nul) >= abs(r))
        print(f"   rho(band_core, {k:12s}) = {r:+.2f}   shift-null sd {np.std(nul):.2f}  p {p:.3f}")
    if ifo == "L1":
        sd = st.dfreq
        print("grid freq dev (Hz): range %.4f..%.4f, sd %.4f; quantiles 0.1%% %.4f 99.9%% %.4f; fraction below -1.0 Hz: %g" % (
            sd.min(), sd.max(), sd.std(), *np.quantile(sd, [.001, .999]), np.mean(sd < -1.0)))
np.savez(SCR + "corr.npz", **out)
