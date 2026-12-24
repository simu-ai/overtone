"""GW170814 L1: the 1 s transient at t-tc in [-6,-5) s; residual vs clean, its spectrum, and the rank p without it."""
import pickle, warnings
import numpy as np
warnings.filterwarnings("ignore")
from overtone.core import Decomposition
from overtone.data import DATA_DIR
from overtone.pipeline import residual_psd, whiten_full
import sys; sys.path.insert(0, "/Users/thijs/Projects/overtone/docs/research/lowbump/code")
from lowbump import periodograms, stats

dec = Decomposition.load(DATA_DIR / "runs" / "GW170814-generic_smart_filters.pkl")
ev = dec.event
for ifo, seg in ev.segments.items():
    fs = seg.fs; tc = ev.gps - seg.t0
    f, P = residual_psd(dec, ifo)
    x = whiten_full(dec.residual(ifo), fs, f, P)
    c = whiten_full(seg.data - dec.known_noise(ifo), fs, f, P)
    s = whiten_full(dec.signal(ifo), fs, f, P)
    i0 = int((tc - 7) * fs)
    for name, y in (("residual", x), ("clean", c), ("template", s)):
        Y = np.fft.rfft(y); fr = np.fft.rfftfreq(len(y), 1 / fs); Y[(fr < 15) | (fr >= 100)] = 0
        yb = np.fft.irfft(Y, len(y))[i0:i0 + int(3 * fs)] ** 2 / (85 / (fs / 2))
        print(ifo, name, "1/4 s band power from -7 s:", " ".join(f"{v:.2f}" for v in yb.reshape(12, -1).mean(1)))
    seg1 = x[int((tc - 6.5) * fs):int((tc - 4.5) * fs)]
    sp = np.abs(np.fft.rfft(seg1 * np.hanning(len(seg1)))) ** 2 * 2 / (fs * (np.hanning(len(seg1)) ** 2).sum()) * fs / 2
    ff = np.fft.rfftfreq(len(seg1), 1 / fs)
    for lo, hi in ((15, 30), (30, 60), (60, 100), (100, 300), (300, 1000)):
        print(ifo, f"  2 s spectrum -6.5..-4.5 s, {lo}-{hi} Hz: {sp[(ff >= lo) & (ff < hi)].mean():.2f}")
    # rank p dropping 4 s segments that touch [-7,-4) (and the same in off-source windows)
    fP, st, PP = periodograms(x, fs)
    n = int(4 * fs); a, b = st / fs, (st + n) / fs
    h0, h1 = -4.0, 1.0
    def w(cn, cut):
        ok = (a >= cn - 32) & (b <= cn + 32) & ((b <= cn + cut) | (a >= cn + h1))
        return stats(fP, PP[ok].mean(0))
    cs = np.arange(48.0, seg.duration - 48 + 1e-9, 64.0); cs = cs[np.abs(cs - tc) >= 64]
    for cut in (h0, -7.0):
        on = w(tc, cut); off = [w(cc, cut) for cc in cs]
        print(ifo, f"hole start {cut}:", {k: (round(on[k], 3), round((1 + sum(o[k] >= on[k] for o in off)) / (len(off) + 1), 3)) for k in ("15-30", "30-60", "60-100", "runmed_max")})
