"""Close-to-merger features of a full-band whitened residual (pre-registered in ../prereg.json).

Per detector and reference time r (the merger: the whitened template's envelope peak; or a fake merger time plus the
same peak offset), the features are:

- ``tf``: excess-power maps. A cell is the mean over a time bin of |analytic band-passed residual|^2 divided by the
  band's mean over clean off-source samples (pure noise gives 1). Four maps: post / pre (mirror) x scaled (t/M,
  f/f220) / absolute (ms, Hz).
- ``echo``: the complex matched filter of the residual with the event's own whitened ringdown (f220, tau220), its
  |.|^2 normalised to a clean off-source mean of 1, sampled at delays d after r (scaled: d*M; absolute: s), the
  pre-merger mirror (scaled), and the periodic-comb statistic C(D) = mean_{k=1..5} rho^2(k D).

Every channel (a band, or the matched filter) is linear in the data, so injections are handled by adding complex
channel outputs (``Channels``) before squaring."""
import numpy as np
import scipy.fft as sfft

MSUN_S = 4.925490947e-6
CAP = 2.0                        # s: no feature reaches beyond this from the reference time
PAD_BAD = 0.010                  # s: a sample with w < 1 within this of a cell or filter support makes it NaN
F_OK = (16.0, 1900.0)
MIN_EVENTS = 10

FS_SC = np.geomspace(0.25, 4.0, 13)                                       # f / f220 band edges
TS_SC = np.concatenate([[0.0], 10.0 * 10 ** (np.arange(13) / 4)])          # t / M bin edges, 0 .. 1e4
FS_AB = np.geomspace(20.0, 2000.0, 13)                                     # Hz
TS_AB = np.array([0, 2, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]) * 1e-3   # s
D_M = np.arange(0, 10001, 4, dtype=float)                                  # echo delays, M
D_S = np.arange(0, 4001) * 0.5e-3                                          # echo delays, s
C_M = np.arange(20, 2001, dtype=float)                                     # comb spacings, M
C_S = np.arange(5e-3, 0.40001, 0.25e-3)                                    # comb spacings, s
NK = 5

NTF_SC = (len(FS_SC) - 1) * (len(TS_SC) - 1)
NTF_AB = (len(FS_AB) - 1) * (len(TS_AB) - 1)
TF_LAYOUT = {"post_sc": NTF_SC, "pre_sc": NTF_SC, "post_ab": NTF_AB, "pre_ab": NTF_AB}
ECHO_LAYOUT = {"echo_M": len(D_M), "echo_S": len(D_S), "echo_pre_M": len(D_M), "comb_M": len(C_M),
               "comb_S": len(C_S)}


def slices(layout):
    out, i = {}, 0
    for k, n in layout.items():
        out[k] = slice(i, i + n)
        i += n
    return out, i


TF_SL, NTF = slices(TF_LAYOUT)
ECHO_SL, NECHO = slices(ECHO_LAYOUT)


def qnm(final_mass_det_msun, a):
    """(f220 Hz, tau220 s): Berti, Cardoso & Will 2006 fits."""
    Mf = final_mass_det_msun * MSUN_S
    f = (1.5251 - 1.1568 * (1 - a) ** 0.1292) / (2 * np.pi * Mf)
    Q = 0.7 + 1.4187 * (1 - a) ** -0.4990
    return f, Q / (np.pi * f)


def band_filter(f, fa, fb):
    """1 on [fa, fb], cos^2 roll-offs of width max(2 Hz, 0.1 (fb - fa)) (as stacks/code/lib.band_filter)."""
    r = max(2.0, 0.1 * (fb - fa))
    H = np.zeros(len(f))
    H[(f >= fa) & (f <= fb)] = 1
    lo = (f > fa - r) & (f < fa)
    H[lo] = np.sin(0.5 * np.pi * (f[lo] - fa + r) / r) ** 2
    hi = (f > fb) & (f < fb + r)
    H[hi] = np.cos(0.5 * np.pi * (f[hi] - fb) / r) ** 2
    return H


def whitened_ringdown(f220, tau, fs, psd_f, psd, n=None, length=4.0):
    """Unit-norm whitened damped sinusoid exp(-t/tau) cos(2 pi f220 t), t >= 0, whitened with the PSD. Returned as
    a length-``n`` array with the ringdown start at index 0 (acausal whitening tail wrapped to the end)."""
    m = int(length * fs)
    t = np.arange(m // 2) / fs
    h = np.zeros(m)
    h[m // 2:] = np.exp(-t / tau) * np.cos(2 * np.pi * f220 * t)
    if psd is None:                  # the stored PSDs underflow float32: assume a flat ASD across the ringdown band
        hw = h
    else:
        ff = sfft.rfftfreq(m, 1 / fs)
        H = sfft.rfft(h) / np.sqrt(np.interp(ff, psd_f, psd))
        H[0] = 0
        hw = sfft.irfft(H, m)
    hw /= np.sqrt(np.sum(hw * hw))
    hw = np.roll(hw, -(m // 2))                  # start at index 0
    if n is None:
        return hw
    out = np.zeros(n)
    out[:m // 2] = hw[:m // 2]
    out[n - m // 2:] = hw[m // 2:]
    return out


class Event:
    """What the features of one event need: grids per detector, ringdown filters, eligibility."""

    def __init__(self, name, prm):
        self.name = name
        self.M = prm["M_s"]
        self.f220, self.tau = prm["f220"], prm["tau220"]
        self.peak = prm["peak"]               # {ifo: s from gps}
        # scaled-map eligibility
        fa, fb = FS_SC[:-1] * self.f220, FS_SC[1:] * self.f220
        self.band_ok_sc = (fa >= F_OK[0]) & (fb <= F_OK[1])
        self.bin_ok_sc = TS_SC[1:] * self.M <= CAP + 1e-12
        self.d_ok_M = D_M * self.M <= CAP + 1e-12
        self.c_ok_M = NK * C_M * self.M <= CAP + 1e-12
        self.c_ok_S = NK * C_S <= CAP + 1e-12

    def channels(self):
        """[(kind, key, fa, fb)]: kind 'sc' / 'ab' bands, 'mf' the ringdown filter."""
        ch = [("sc", b, FS_SC[b] * self.f220, FS_SC[b + 1] * self.f220) for b in range(len(FS_SC) - 1)
              if self.band_ok_sc[b]]
        ch += [("ab", b, FS_AB[b], FS_AB[b + 1]) for b in range(len(FS_AB) - 1)]
        ch.append(("mf", 0, None, None))
        return ch


class Series:
    """One detector's data: x (whitened, gated by w), w, t0 (s from gps of sample 0), fs."""

    def __init__(self, x, w, t0, fs):
        self.x, self.w, self.t0, self.fs, self.n = x, w, t0, fs, len(x)
        bad = (w < 1.0).astype(np.int32)
        self.badcum = np.concatenate([[0], np.cumsum(bad)])

    def idx(self, t):
        return np.round((np.asarray(t) - self.t0) * self.fs).astype(np.int64)

    def any_bad(self, i0, i1):
        i0 = np.clip(i0, 0, self.n)
        i1 = np.clip(i1, 0, self.n)
        return (self.badcum[i1] - self.badcum[i0]) > 0


def channel_outputs(X, n, fs, ev, psd_f, psd, kind, fa, fb):
    """Complex output of one channel on the full series from its rfft X."""
    f = sfft.rfftfreq(n, 1 / fs)
    if kind == "mf":
        Hm = sfft.rfft(whitened_ringdown(ev.f220, ev.tau, fs, psd_f, psd, n))
        P = X * np.conj(Hm)
    else:
        P = X * band_filter(f, fa, fb)
    Z = np.zeros(n, dtype=np.complex128)
    Z[:len(P)] = 2 * P
    Z[0] = 0
    return sfft.ifft(Z, workers=1)


def _bin_cells(S, C, refs, edges, sign, pad):
    """Mean of power (cumsum C) over bins [r + e_lo, r + e_hi) (sign +1) or [r - e_hi, r - e_lo) (sign -1),
    refs (nr,), edges (nb+1,) s. NaN if a bad sample within pad."""
    if sign > 0:
        lo, hi = refs[:, None] + edges[None, :-1], refs[:, None] + edges[None, 1:]
    else:
        lo, hi = refs[:, None] - edges[None, 1:], refs[:, None] - edges[None, :-1]
    i0, i1 = S.idx(lo), S.idx(hi)
    i1 = np.maximum(i1, i0 + 1)
    ok = (i0 >= 0) & (i1 <= S.n)
    i0c, i1c = np.clip(i0, 0, S.n), np.clip(i1, 0, S.n)
    v = (C[i1c] - C[i0c]) / (i1c - i0c)
    p = int(round(pad * S.fs))
    v[~ok | S.any_bad(i0 - p, i1 + p)] = np.nan
    return v


def tf_from_power(S, ev, p, refs, kind, b):
    """{'post_sc'|...: (nr, nbins)} rows of one band's cells (already normalised power p)."""
    C = np.concatenate([[0.0], np.cumsum(p)])
    if kind == "sc":
        e = TS_SC * ev.M
        post, pre = _bin_cells(S, C, refs, e, +1, PAD_BAD), _bin_cells(S, C, refs, e, -1, PAD_BAD)
        post[:, ~ev.bin_ok_sc] = np.nan
        pre[:, ~ev.bin_ok_sc] = np.nan
        return {"post_sc": post, "pre_sc": pre}
    return {"post_ab": _bin_cells(S, C, refs, TS_AB, +1, PAD_BAD),
            "pre_ab": _bin_cells(S, C, refs, TS_AB, -1, PAD_BAD)}


def echo_from_power(S, ev, rho2, refs):
    """{'echo_M', 'echo_S', 'echo_pre_M', 'comb_M', 'comb_S': (nr, n)} from normalised rho^2 (filter output at t is
    the ringdown starting at t)."""
    p0 = int(round(PAD_BAD * S.fs))
    p1 = int(np.ceil((10 * ev.tau + PAD_BAD) * S.fs))

    def at(t):
        i = S.idx(t)
        ok = (i >= 0) & (i < S.n)
        v = rho2[np.clip(i, 0, S.n - 1)].astype(np.float64)
        v[~ok | S.any_bad(i - p0, i + p1)] = np.nan
        return v

    r = refs[:, None]
    out = {"echo_M": at(r + D_M[None, :] * ev.M), "echo_S": at(r + D_S[None, :]),
           "echo_pre_M": at(r - D_M[None, :] * ev.M)}
    out["echo_M"][:, ~ev.d_ok_M] = np.nan
    out["echo_pre_M"][:, ~ev.d_ok_M] = np.nan
    k = np.arange(1, NK + 1)
    cm = np.mean([at(r + kk * C_M[None, :] * ev.M) for kk in k], axis=0)
    cm[:, ~ev.c_ok_M] = np.nan
    cs = np.mean([at(r + kk * C_S[None, :]) for kk in k], axis=0)
    cs[:, ~ev.c_ok_S] = np.nan
    out["comb_M"], out["comb_S"] = cm, cs
    return out


def assemble(ev, nr, parts):
    """(tf (nr, NTF), echo (nr, NECHO)) from the per-channel outputs [(kind, b, dict)]."""
    tf = np.full((nr, NTF), np.nan)
    echo = np.full((nr, NECHO), np.nan)
    nsc, nab = len(TS_SC) - 1, len(TS_AB) - 1
    for kind, b, d in parts:
        if kind == "mf":
            for k, v in d.items():
                echo[:, ECHO_SL[k]] = v
            continue
        nt = nsc if kind == "sc" else nab
        for k, v in d.items():
            s = TF_SL[k]
            tf[:, s.start + b * nt: s.start + (b + 1) * nt] = v
    return tf, echo


def norm_mask(S, protect, edge=16.0):
    """Clean off-source samples for the normalisations: w == 1, >= edge s inside, outside [p0-5, p1+5]."""
    t = S.t0 + np.arange(S.n) / S.fs
    return (S.w >= 1.0) & (t >= t[0] + edge) & (t <= t[-1] - edge) & ~((t >= protect[0] - 5) & (t <= protect[1] + 5))
