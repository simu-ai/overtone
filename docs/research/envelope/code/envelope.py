"""Envelope (instantaneous power) of the residual vs phase-randomised Gaussian surrogates. No band-pass.

Variants per detector: raw (un-whitened residual), white (full-band whitened, overtone.pipeline.whiten_full with the
residual's own PSD), and a partition-of-unity filter bank on the whitened residual (cos^2 windows in log2 f centred on
8..2048 Hz; the amplitude responses sum to exactly 1 at every frequency, so no frequency gets net gain and the bands
add back to the full-band whitened residual).

Envelope = |analytic signal|^2, block-averaged to 128 Hz. Protected window (and 2 s around it) zeroed -> gap, excluded
from every statistic. Surrogates: |FFT| of the gapped residual with uniform random phases (same PSD incl. lines,
stationary, Gaussian), gapped identically, processed identically.

uv run python docs/research/envelope/code/envelope.py GW150914 [...]
"""
import pickle
import sys

import numpy as np
import scipy.fft as sf

from overtone.core import Decomposition
from overtone.pipeline import residual_psd

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/envelope"
FS_E = 128                       # envelope rate (Hz)
NSUR = 3
CENTRES = 2.0 ** np.arange(3, 12)   # 8 .. 2048 Hz
WIN_T = [0.125, 0.5, 2, 8, 32, 128]   # block lengths for power-variance ratio
NSEG_MOD = 512 * FS_E            # modulation-spectrum Welch segment (512 s -> ~2 mHz resolution)


def bank(f):
    """Partition of unity in log2 f: cos^2 windows of half-width 1 octave; first band flat below 8 Hz."""
    lf = np.log2(np.maximum(f, 1e-3))
    W = []
    for c in np.log2(CENTRES):
        w = np.cos(np.pi / 2 * np.clip(lf - c, -1, 1)) ** 2
        if c == np.log2(CENTRES[0]):
            w[lf < c] = 1.0
        if c == np.log2(CENTRES[-1]):
            w[lf > c] = 1.0
        W.append(w)
    W = np.array(W)
    assert np.allclose(W.sum(0), 1.0)
    return W


def envelope(X, n, filt=None):
    """|analytic|^2 from one-sided spectrum X (rfft of length n), optionally weighted by filt; block mean to FS_E."""
    Y = X if filt is None else X * filt
    Z = np.zeros(n, complex)
    m = len(Y)
    Z[:m] = Y
    Z[1:m - (1 if n % 2 == 0 else 0)] *= 2
    a = sf.ifft(Z, workers=2)
    p = (a.real ** 2 + a.imag ** 2)
    k = len(p) // (4096 // FS_E) * (4096 // FS_E)
    return p[:k].reshape(-1, 4096 // FS_E).mean(1)


def stats(p, good, t):
    """p: envelope series at FS_E; good: bool mask (not gap). Returns modulation spectrum, block-variance ratios."""
    mu = p[good].mean()
    q = np.where(good, p / mu - 1.0, 0.0)
    # modulation spectrum (Welch, Hann, half overlap), normalised by mean power -> units 1/Hz of relative power
    w = np.hanning(NSEG_MOD)
    S = []
    for s in range(0, len(q) - NSEG_MOD + 1, NSEG_MOD // 2):
        S.append(np.abs(np.fft.rfft(q[s:s + NSEG_MOD] * w)) ** 2 / (FS_E * (w ** 2).sum()) * 2)
    fm = np.fft.rfftfreq(NSEG_MOD, 1 / FS_E)
    out = {"fm": fm, "mod": np.mean(S, 0)}
    # single long periodogram for narrow lines
    full = np.abs(np.fft.rfft(q)) ** 2 / (FS_E * len(q)) * 2
    out["fl"], out["modl"] = np.fft.rfftfreq(len(q), 1 / FS_E), full
    # variance of block-mean relative power for several window lengths (blocks fully outside gap)
    bv = {}
    for T in WIN_T:
        L = int(T * FS_E)
        nb = len(q) // L
        g = good[:nb * L].reshape(nb, L).all(1)
        bm = q[:nb * L].reshape(nb, L).mean(1)[g]
        bv[T] = bm.var()
    out["bvar"] = bv
    # 1-s block power, for on/off-source comparison
    L = FS_E
    nb = len(q) // L
    out["p1"] = (q[:nb * L].reshape(nb, L).mean(1) + 1.0)
    out["g1"] = good[:nb * L].reshape(nb, L).all(1)
    out["t1"] = t[:nb * L].reshape(nb, L)[:, 0]
    return out


def run(event):
    dec = Decomposition.load(f"data/runs/{event}-generic-spin_smart_filters.pkl")
    res = {}
    rng = np.random.default_rng(sum(map(ord, event)))
    for ifo, seg in dec.event.segments.items():
        x = dec.residual(ifo).astype(float).copy()
        n, fs = seg.n, seg.fs
        t = seg.t0 + seg.times - dec.event.gps
        ok = seg.fit_mask()
        t_bad = t[~ok]
        a, b = t_bad.min(), t_bad.max()
        # Whiten the WHOLE series first (as pipeline.whitened_residual; PSD from unprotected samples only, nothing is
        # fitted). Then excise, on the whitened (and, separately, the raw) series, the protected window +- 4 s and 8 s
        # at each segment end with 1-s cos^2 ramps lying INSIDE the excised region. Why: the FFT wrap step and the
        # protected-window content put localized power into the full-length periodogram (whitened power ~30-60x at
        # 1.9-2 kHz); a phase-randomised surrogate would spread it over the hour. A taper on the RAW series before
        # whitening is worse (leaks <10 Hz power into 10-20 Hz, amplified ~1e3 by whitening). Excised region is also
        # excluded from every statistic.
        M = 4.0
        gap = (t >= a - M) & (t <= b + M)
        gap |= (seg.times < 2 * M) | (seg.times > seg.duration - 2 * M)
        ne = int(fs)
        taper = (~gap).astype(float)
        ramp = np.sin(np.pi / 2 * np.arange(1, ne + 1) / ne) ** 2
        edges = np.flatnonzero(np.diff(gap.astype(int)))
        for e in edges:
            if gap[e] and not gap[e + 1]:          # gap ends at e: ramp up over the last second of the gap
                taper[e - ne + 1:e + 1] = ramp
            else:                                  # gap starts at e+1: ramp down over its first second
                taper[e + 1:e + 1 + ne] = ramp[::-1]
        f, P = residual_psd(dec, ifo)
        fr = np.fft.rfftfreq(n, 1 / fs)
        sw = np.sqrt(np.interp(fr, f, P) * fs / 2)
        sw[0] = np.inf
        W = bank(fr)
        k = n // (4096 // FS_E) * (4096 // FS_E)
        te = t[:k].reshape(-1, 4096 // FS_E)[:, 0]
        ge = ~gap[:k].reshape(-1, 4096 // FS_E).any(1)
        Xr0 = sf.rfft(x * taper, workers=2)
        Xw0 = sf.rfft(sf.irfft(sf.rfft(x, workers=2) / sw, n, workers=2) * taper, workers=2)
        # low-frequency share of raw residual power
        pw = np.abs(Xr0) ** 2
        lowshare = {c: float(pw[fr < c].sum() / pw.sum()) for c in (10, 15, 20, 30)}
        R = {"lowshare": lowshare, "data": None, "sur": []}
        for r in range(NSUR + 1):
            if r == 0:
                X, Xw = Xr0, Xw0
            else:
                ph = np.exp(2j * np.pi * rng.random(len(Xr0)))
                ph[0] = 1
                rs = lambda Y: sf.rfft(sf.irfft(np.abs(Y) * ph, n, workers=2) * taper, workers=2)
                X, Xw = rs(Xr0), rs(Xw0)
            V = {}
            pw = envelope(Xw, n)
            # glitch gate: 0.5-s blocks of full-band whitened power > 3x median (dilated +-1 s); Gaussian never trips
            L = FS_E // 2
            nb = len(pw) // L
            bm = pw[:nb * L].reshape(nb, L).mean(1)
            fl = bm > 3 * np.median(bm[ge[:nb * L].reshape(nb, L).all(1)])
            fl = np.convolve(fl, np.ones(5), "same") > 0
            gate = np.zeros(len(pw), bool)
            gate[:nb * L] = np.repeat(fl, L)
            gg = ge & ~gate
            series = {"raw": envelope(X, n), "white": pw}
            for c, w in zip(CENTRES, W):
                series[f"b{int(c)}"] = envelope(Xw, n, w)
            for v, ps in series.items():
                V[v] = {"all": stats(ps, ge, te), "gated": stats(ps, gg, te)}
            V["_gatefrac"] = float(1 - gg.sum() / ge.sum())
            if r == 0:
                R["data"] = V
            else:
                for v in V.values():
                    if isinstance(v, dict):
                        for z in v.values():
                            z.pop("p1"); z.pop("t1"); z.pop("g1")
                R["sur"].append(V)
            print(event, ifo, r, flush=True)
        res[ifo] = R
    pickle.dump(res, open(f"{OUT}/{event}.pkl", "wb"))


if __name__ == "__main__":
    for e in sys.argv[1:]:
        run(e)
