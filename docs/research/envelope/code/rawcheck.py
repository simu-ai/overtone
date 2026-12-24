"""Is the on-source band-power excess in the data or made by the subtraction? 1-s block power of the whitened
residual vs whitened raw strain (each whitened by its OWN median-Welch PSD over unprotected samples), bands from the
partition-of-unity bank, same excision and glitch gate as envelope.py. Writes {event}_raw.pkl.

uv run python docs/research/envelope/code/rawcheck.py
"""
import pickle
import sys

import numpy as np
import scipy.fft as sf
from scipy.signal._spectral_py import _median_bias

sys.path.insert(0, "docs/research/envelope/code")
from envelope import CENTRES, FS_E, bank, envelope  # noqa: E402
from overtone.core import Decomposition  # noqa: E402

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/envelope"
BANDS = {"b64": 64, "b512": 512, "b32": 32, "b128": 128}


def psd(x, ok, fs, seconds=4.0):
    n = int(seconds * fs)
    w = np.hanning(n)
    norm = fs * (w ** 2).sum()
    P = [2 * np.abs(np.fft.rfft((x[s:s + n] - x[s:s + n].mean()) * w)) ** 2 / norm
         for s in range(0, len(x) - n + 1, n // 2) if ok[s:s + n].all()]
    return np.fft.rfftfreq(n, 1 / fs), np.median(P, axis=0) / _median_bias(len(P))


for e in ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521"]:
    dec = Decomposition.load(f"data/runs/{e}-generic-spin_smart_filters.pkl")
    out = {}
    for ifo, seg in dec.event.segments.items():
        n, fs = seg.n, seg.fs
        t = seg.t0 + seg.times - dec.event.gps
        ok = seg.fit_mask()
        a, b = t[~ok].min(), t[~ok].max()
        gap = (t >= a - 4) & (t <= b + 4)
        gap |= (seg.times < 8) | (seg.times > seg.duration - 8)
        fr = np.fft.rfftfreq(n, 1 / fs)
        W = bank(fr)
        k = n // (4096 // FS_E) * (4096 // FS_E)
        te = t[:k].reshape(-1, 4096 // FS_E)[:, 0]
        ge = ~gap[:k].reshape(-1, 4096 // FS_E).any(1)
        out[ifo] = {}
        for name, x in (("residual", dec.residual(ifo)), ("strain", seg.data)):
            f, P = psd(x, ok, fs)
            Xw = sf.rfft(x, workers=2) / np.sqrt(np.interp(fr, f, P) * fs / 2)
            Xw[0] = 0
            pw = envelope(Xw, n)
            L = FS_E // 2
            nb = len(pw) // L
            bm = pw[:nb * L].reshape(nb, L).mean(1)
            fl = bm > 3 * np.median(bm[ge[:nb * L].reshape(nb, L).all(1)])
            fl = np.convolve(fl, np.ones(5), "same") > 0
            gg = ge.copy()
            gg[:nb * L] &= ~np.repeat(fl, L)
            res = {}
            for bn, c in BANDS.items():
                p = envelope(Xw, n, W[list(CENTRES).index(c)])
                L1 = FS_E
                nb1 = len(p) // L1
                g1 = gg[:nb1 * L1].reshape(nb1, L1).all(1)
                p1 = p[:nb1 * L1].reshape(nb1, L1).mean(1)
                res[bn] = {"t1": te[:nb1 * L1].reshape(nb1, L1)[:, 0], "p1": p1 / p1[g1].mean(), "g1": g1}
            out[ifo][name] = res
        print(e, ifo, flush=True)
    pickle.dump(out, open(f"{OUT}/{e}_raw.pkl", "wb"))
