"""Wavelet-packet coefficient statistics near a reference time (pre-registered in ../prereg.json).

Per detector and reference time r (the merger: the whitened template's envelope peak; or a fake time plus the same
peak offset) a stretch [r + p0' - 70, r + 6] of the gated whitened residual (p0' = p0 - peak offset) is transformed
(sym8, periodization, levels 3..8, frequency-ordered nodes). Every coefficient is standardised by its node's rms over
the reference stretch [p0' - 64, p0' - 4) of that detector-event, u' = c / sigma_pre. Per window we keep

- ``vnode`` (15, 504): mean u'^2 per node (NaN where no coefficient);
- ``band`` (15, NB, 15): per (level, octave) band the count n, sum u'^2, sum u'^4 and a 12-bin histogram of |u'|;
- ``ref`` (NB, 14): the reference stretch's n, sum u'^4 and histogram (sum u'^2 = n by construction).

Windows 0-4: [0, T), 5-9: [0.05, T), 10-14: [p0' - T, p0') for T = 0.25, 0.5, 1, 2, 4 s.
A coefficient is dropped if a sample with w < 1 lies within its support."""
import numpy as np
import pywt

WAVELET = "sym8"
LEVELS = (3, 4, 5, 6, 7, 8)
FS = 4096.0
NYQ = FS / 2
PRE, POST = 70.0, 6.0                       # stretch [r + p0' - PRE, r + POST]
TS = (0.25, 0.5, 1.0, 2.0, 4.0)
REF = (-64.0, -4.0)                         # relative to p0'
SKIP = 0.05
EDGE = 16.0
OCT = np.array([0, 16, 32, 64, 128, 256, 512, 1024, 2048.0])
HIST = np.array([0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, np.inf])
NH = len(HIST) - 1
WNAMES = [f"post0_{T:g}" for T in TS] + [f"post50_{T:g}" for T in TS] + [f"mirror_{T:g}" for T in TS]
NW = len(WNAMES)
POSTW = list(range(10))
MIRW = list(range(10, 15))

# nodes and bands
NODE_L, NODE_K, NODE_FC = [], [], []
for _j in LEVELS:
    for _k in range(2 ** _j):
        NODE_L.append(_j), NODE_K.append(_k), NODE_FC.append((_k + 0.5) * NYQ / 2 ** _j)
NODE_L, NODE_K, NODE_FC = np.array(NODE_L), np.array(NODE_K), np.array(NODE_FC)
NN = len(NODE_L)
_oct = np.searchsorted(OCT, NODE_FC) - 1
BANDS = sorted({(j, o) for j, o in zip(NODE_L, _oct)})
NB = len(BANDS)
NODE_BAND = np.array([BANDS.index((j, o)) for j, o in zip(NODE_L, _oct)])
BAND_LABEL = []                             # label: the frequency range the band's nodes cover
for _b in range(NB):
    _m = NODE_BAND == _b
    _bw = NYQ / 2 ** BANDS[_b][0]
    BAND_LABEL.append(f"L{BANDS[_b][0]} {NODE_FC[_m].min() - _bw / 2:g}-{NODE_FC[_m].max() + _bw / 2:g} Hz")
LEVEL_SL = {j: slice(int(np.flatnonzero(NODE_L == j)[0]), int(np.flatnonzero(NODE_L == j)[-1]) + 1) for j in LEVELS}


def wpt(x, levels=LEVELS):
    """{j: (2^j, len(x)/2^j)} frequency-ordered wavelet-packet coefficients (row k = band [k, k+1) NYQ/2^j)."""
    a = np.asarray(x, dtype=np.float64)[None, :]
    out = {}
    for j in range(1, max(levels) + 1):
        lo, hi = pywt.dwt(a, WAVELET, mode="periodization", axis=-1)
        a = np.stack([lo, hi], 1).reshape(-1, lo.shape[-1])
        if j in levels:
            k = np.arange(2 ** j)
            out[j] = a[k ^ (k >> 1)]
    return out


def _calibrate():
    """delta[j] (2^j,) samples: centre of coefficient i of node k = i 2^j + delta[j][k]; half[j]: support half-width
    (99.9 % of the impulse-response energy, max over nodes and positions, + the spread of delta over nodes)."""
    n = 2 ** 15
    delta = {j: np.zeros(2 ** j) for j in LEVELS}
    half = {j: 0.0 for j in LEVELS}
    pos = n // 2 + np.arange(0, 256, 16)
    acc = {j: [] for j in LEVELS}
    for m in pos:
        e = np.zeros(n)
        e[m] = 1.0
        c = wpt(e)
        for j in LEVELS:
            E = c[j] ** 2
            i = np.arange(E.shape[1])
            ic = (E * i).sum(1) / E.sum(1)
            d = m - ic * 2 ** j
            acc[j].append(d)
            # radius holding 99.9 % energy, per node
            dist = np.abs(i[None, :] * 2 ** j + d[:, None] - m)
            for k in range(E.shape[0]):
                o = np.argsort(dist[k])
                cum = np.cumsum(E[k, o]) / E[k].sum()
                half[j] = max(half[j], float(dist[k, o][np.searchsorted(cum, 0.999)]))
    for j in LEVELS:
        delta[j] = np.mean(acc[j], axis=0)
        half[j] += float(np.ptp(delta[j])) + 2 ** j
    return delta, half


DELTA, HALF = _calibrate()


class Det:
    """One detector: x (whitened * w, float64), bad cumsum of w < 1, t0 (s from gps of sample 0), n."""

    def __init__(self, x, w, t0, fs=FS):
        assert fs == FS, fs
        self.x, self.t0, self.n = x, t0, len(x)
        self.badcum = np.concatenate([[0], np.cumsum(w < 1.0)]).astype(np.int64)

    def stretch(self, r, p0r, bounds=None):
        """(i_start, L): sample range of the stretch for reference r, snapped to the 256-sample grid. Default
        [r + p0r - PRE, r + POST]; with ``bounds`` (fallback reference) [min - 6, max + 6] clipped to the data."""
        if bounds is None:
            i0 = int(np.floor(((r + p0r - PRE) - self.t0) * FS / 256)) * 256
            L = int(np.ceil((POST - p0r + PRE) * FS / 256)) * 256
        else:
            i0 = max(0, int(np.floor(((r + bounds.min() - 6) - self.t0) * FS / 256)) * 256)
            i1 = min(self.n // 256 * 256, int(np.ceil(((r + bounds.max() + 6) - self.t0) * FS / 256)) * 256)
            L = i1 - i0
        assert i0 >= 0 and i0 + L <= self.n, (r, i0, L, self.n)
        return i0, L

    def fallback_bounds(self, r, p0r):
        """None if the default construction fits (stretch inside the data, reference >= EDGE s inside); else the
        windows with the reference clipped to >= EDGE s inside the span start, or, if < 20 s of it remain,
        moved to [6, 66) s after r (deviation from the pre-registration for the on-source of 3 short-lead events)."""
        start = self.t0 + EDGE - r
        i0 = int(np.floor(((r + p0r - PRE) - self.t0) * FS / 256)) * 256
        if i0 >= 0 and p0r + REF[0] >= start:
            return None
        b = windows(p0r)
        lo = max(p0r + REF[0], start)
        b[-1] = (lo, p0r + REF[1]) if p0r + REF[1] - lo >= 20 else (6.0, 66.0)
        return b

    def bad_level(self, i0, j, nj):
        """(nj,) bool: coefficient support (level-mean centre +- HALF[j]) touches w < 1."""
        c = i0 + np.arange(nj) * 2 ** j + DELTA[j].mean()
        a = np.clip(np.floor(c - HALF[j]).astype(np.int64), 0, self.n)
        b = np.clip(np.ceil(c + HALF[j]).astype(np.int64) + 1, 0, self.n)
        e = int(EDGE * FS)                      # also: support within EDGE s of the span ends
        return ((self.badcum[b] - self.badcum[a]) > 0) | (c - HALF[j] < e) | (c + HALF[j] > self.n - e)


def windows(p0r):
    """(16, 2) window bounds relative to r: the 15 test windows, then the reference stretch."""
    w = [(0.0, T) for T in TS] + [(SKIP, T) for T in TS] + [(p0r - T, p0r) for T in TS]
    w.append((p0r + REF[0], p0r + REF[1]))
    return np.array(w)


def _ranges(i0, j, t_rel0, bounds):
    """index ranges (nwin, 2^j, 2) of coefficients whose centre time lies in each window. t_rel0: time of the
    stretch's first sample relative to r."""
    # centre time rel r = t_rel0 + (i 2^j + delta)/FS  in [a, b)  <=>  i in [ceil(((a - t_rel0) FS - delta)/2^j), ...)
    d = DELTA[j][None, :]
    lo = np.ceil(((bounds[:, :1] - t_rel0) * FS - d) / 2 ** j).astype(np.int64)
    hi = np.ceil(((bounds[:, 1:] - t_rel0) * FS - d) / 2 ** j).astype(np.int64)
    return lo, hi


def features(det, r, p0r, coeffs=None, i0=None, sig=None):
    """Features of one detector at reference r (relative to gps). coeffs/i0: a precomputed transform of the stretch
    (for injections); sig: per-node reference rms to reuse ({j: (2^j,)}). Returns dict vnode, band, ref, sig."""
    fb = det.fallback_bounds(r, p0r)
    bounds = windows(p0r) if fb is None else fb
    if coeffs is None:
        i0, L = det.stretch(r, p0r, fb)
        coeffs = wpt(det.x[i0:i0 + L])
    t_rel0 = det.t0 + i0 / FS - r
    vnode = np.full((NW, NN), np.nan)
    band = np.zeros((NW, NB, 3 + NH))
    ref = np.zeros((NB, 2 + NH))
    ncnt = np.zeros((NW, NN))                       # for the trimmed (secondary) variant: count and largest u'^2
    vmax = np.zeros((NW + 1, NN))                   # per node and window (row NW: the reference)
    sig_out = {}
    for j in LEVELS:
        C = coeffs[j]
        nk, nj = C.shape
        good = ~det.bad_level(i0, j, nj)
        lo, hi = _ranges(i0, j, t_rel0, bounds)
        lo, hi = np.clip(lo, 0, nj), np.clip(hi, 0, nj)
        g = good.astype(np.float64)
        cg = np.concatenate([np.zeros(1), np.cumsum(g)])
        if sig is None:
            c2c = np.concatenate([np.zeros((nk, 1)), np.cumsum(C * C * g[None, :], 1)], 1)
            rr = np.arange(nk)
            nref = cg[hi[-1]] - cg[lo[-1]]
            s = np.sqrt((c2c[rr, hi[-1]] - c2c[rr, lo[-1]]) / np.maximum(nref, 1))
            s[(nref < 50) | (s <= 0)] = np.nan
        else:
            s = sig[j]
        sig_out[j] = s
        ok = np.isfinite(s)
        G = g[None, :] * ok[:, None]                       # (nk, nj) weights: good coefficient of a usable node
        U2 = (C / np.where(ok, s, 1.0)[:, None]) ** 2 * G
        hb = np.searchsorted(HIST, np.sqrt(U2), side="right") - 1
        oh = (hb[..., None] == np.arange(NH)) & (G[..., None] > 0)
        mom = np.stack([G, U2, U2 * U2], 2)
        cm = np.concatenate([np.zeros((nk, 1, 3)), np.cumsum(mom, 1)], 1)
        ch = np.concatenate([np.zeros((nk, 1, NH), np.int32), np.cumsum(oh, 1, dtype=np.int32)], 1)
        del oh, hb, mom
        rr = np.arange(nk)[None, :]
        win = np.concatenate([cm[rr, hi] - cm[rr, lo], (ch[rr, hi] - ch[rr, lo]).astype(np.float64)], 2)
        sl = LEVEL_SL[j]
        ncnt[:, sl] = win[:NW, :, 0]
        for w in range(NW + 1):
            a, b = int(lo[w].min()), int(hi[w].max())
            if b > a:
                ar = np.arange(a, b)
                inw = (ar[None, :] >= lo[w][:, None]) & (ar[None, :] < hi[w][:, None])
                vmax[w, sl] = np.where(inw, U2[:, a:b], 0.0).max(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            vnode[:, sl] = np.where(win[:NW, :, 0] > 0, win[:NW, :, 1] / win[:NW, :, 0], np.nan)
        bidx = NODE_BAND[sl]
        for b in np.unique(bidx):
            m = bidx == b
            band[:, b] = win[:NW, m].sum(1)
            ref[b] = np.concatenate([win[-1, m, :1].sum(0), win[-1, m, 2:].sum(0)])
    return {"vnode": vnode, "band": band, "ref": ref, "sig": sig_out, "fallback": fb, "ncnt": ncnt, "vmax": vmax}


# ---------------- stacked statistics ----------------

def stack_stats(vsum, vcnt, bsum, rsum, csum, ccnt):
    """Cells of every family from stacked sums. vsum, vcnt: (..., NW, NN); bsum: (..., NW, NB, 3+NH);
    rsum: (..., NB, 2+NH); csum, ccnt: (..., NW, NB). Returns {family: (..., NW, ncell)}."""
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"Vn": np.where(vcnt >= 10, vsum / vcnt, np.nan)}
        n, s2, s4, h = bsum[..., 0], bsum[..., 1], bsum[..., 2], bsum[..., 3:]
        nr, s4r, hr = rsum[..., 0], rsum[..., 1], rsum[..., 2:]
        nr_, s4r_, hr_ = nr[..., None, :], s4r[..., None, :], hr[..., None, :, :]
        out["V"] = s2 / n
        out["K"] = (s4 / n) / (s2 / n) ** 2 - s4r_ / nr_
        for x, name in ((3.0, "T3"), (4.0, "T4"), (5.0, "T5")):
            k = int(np.flatnonzero(HIST == x)[0])
            out[name] = h[..., k:].sum(-1) / n - hr_[..., k:].sum(-1) / nr_
        out["AD"] = ad_signed(h, np.broadcast_to(hr_, h.shape))
        out["C"] = np.where(ccnt >= 10, csum / ccnt, np.nan)
        enough = n > 0
        for f in ("V", "K", "T3", "T4", "T5", "AD"):
            out[f] = np.where(enough, out[f], np.nan)
    return out


FAMILIES = ["Vn", "V", "K", "T3", "T4", "T5", "AD", "C"]


def ad_signed(hp, hr):
    """Signed binned two-sample Anderson-Darling: + where the window's survival function of |u'| exceeds the
    reference's. hp, hr: (..., NH) counts."""
    Np, Nr = hp.sum(-1), hr.sum(-1)
    N = Np + Nr
    with np.errstate(invalid="ignore", divide="ignore"):
        Sp = 1 - np.cumsum(hp, -1)[..., :-1] / Np[..., None]
        Sr = 1 - np.cumsum(hr, -1)[..., :-1] / Nr[..., None]
        H = np.cumsum(hp + hr, -1)
        Hs = 1 - H[..., :-1] / N[..., None]                      # pooled survival at the bin's upper edge
        dH = (hp + hr)[..., :-1] / N[..., None]
        d = Sp - Sr
        term = np.where(Hs * (1 - Hs) > 0, d * np.abs(d) / (Hs * (1 - Hs)) * dH, 0.0)
        return (Np * Nr / N) * term.sum(-1)
