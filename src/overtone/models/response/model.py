"""Detector response: the common gain wobble g(t) of one detector, measured from strong isolated violin lines on
unprotected samples only, in-painted across the protected window and fixed per run. Its template is zero; line
models that declare ``requires = ("response",)`` modulate their own templates by (1 + c g(t))."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import legendre

from overtone.core.component import Component, Footprint
from overtone.core.segment import Event, Segment
from overtone.dsp import fade_gaps

REFINE = 0.01           # Hz, search range around a nominal line frequency
SNR_NEAR = 0.5          # Hz, half-width of the bins used for the peak-SNR noise floor
SNR_EXCLUDE = 0.05      # Hz, excluded around the line from that floor
NB_MIN_OFFSET = 0.02    # Hz, a neighbour must be at least this far from the line (and from other neighbours)
NB_MIN_POWER = 1e-4     # neighbour power relative to the line's
NB_ORDER = 2            # Legendre order of each neighbour's envelope
N_FAKE_GAPS = 10        # minimum number of fake gaps for the in-paint error
# test-mass violin fundamentals and their 2nd/3rd harmonics: where reference_lines="census" looks for lines
CENSUS_REGIONS = ((480.0, 530.0), (950.0, 1060.0), (1440.0, 1560.0))


@dataclass
class ResponseState:
    t: np.ndarray            # s from segment start, uniform grid of step 1/(2 halfwidth)
    g: np.ndarray            # fractional gain change, low-passed; in-painted where `measured` is False
    measured: np.ndarray     # bool; False near the segment ends and around protected intervals
    lines: tuple[float, ...] # refined frequencies of the reference lines actually used (Hz)
    inpaint_rms: float       # rms error of the linear in-painting over a gap like the protected one
    g_merger: float          # g at the merger time (in-painted if the merger is protected)
    g_merger_err: float      # = inpaint_rms
    lowpass_hz: float


def _per_ifo(value, ifo, name=None):
    """``value[ifo]`` for a per-ifo dict, else ``value``. With ``name``, a missing entry is a ValueError."""
    if not isinstance(value, dict):
        return value
    if name is not None and ifo not in value:
        raise ValueError(f"response: setting {name!r} has no entry for {ifo!r}")
    return value.get(ifo)


def _interp_peak(P, k):
    """Fractional bin of the peak at bin ``k`` (parabolic interpolation of the log power)."""
    a, b, c = np.log(P[k - 1:k + 2] + 1e-300)
    den = a - 2 * b + c
    return k + (float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < 0 else 0.0)


def _refine(P, T, f0):
    """Peak of the Hann-window power spectrum ``P`` (bin spacing 1/T) within f0 ± REFINE, with parabolic
    interpolation of the log power. Returns (frequency, peak bin)."""
    lo, hi = int(np.floor((f0 - REFINE) * T)), int(np.ceil((f0 + REFINE) * T))
    lo, hi = max(lo, 1), min(hi, len(P) - 2)
    k = lo + int(np.argmax(P[lo:hi + 1]))
    return _interp_peak(P, k) / T, k


def _line_bin(Q, Ts, f):
    """Bin of the largest power within ±1 bin of frequency f in ``Q`` (bin spacing 1/Ts)."""
    k = int(round(f * Ts))
    return k - 1 + int(np.argmax(Q[k - 1:k + 2]))


def _peak_snr(Q, Ts, f):
    """Peak SNR of the line at f: its power in ``Q`` (largest bin within ±1 bin) over the median power of the bins
    within ±SNR_NEAR Hz, excluding ±SNR_EXCLUDE Hz around the line."""
    k = _line_bin(Q, Ts, f)
    hw, ex = int(SNR_NEAR * Ts), int(np.ceil(SNR_EXCLUDE * Ts))
    idx = np.arange(max(k - hw, 1), min(k + hw + 1, len(Q)))
    floor = np.median(Q[idx[np.abs(idx - k) > ex]])
    return float(Q[k] / floor) if floor > 0 else 0.0


def _flat_mask(d, half):
    """1 for |d| <= half/2, cos^2 taper to 0 at |d| = half."""
    a = np.clip((np.abs(d) - half / 2) / (half / 2), 0, 1)
    return np.cos(np.pi / 2 * a) ** 2


def _baseband(X, n, T, f, half):
    """Complex baseband of the band f ± half at times m/(2 half), m = 0..M-1 (M = 2 half T), from the rfft ``X``
    of n real samples: a line A cos(2 pi f t + phi) gives A exp(i phi)."""
    M = int(round(2 * half * T))
    k0 = int(round(f * T))
    hw = int(np.floor(half * T))
    k = np.arange(max(k0 - hw, 0), min(k0 + hw + 1, len(X)))
    d = k / T - f
    Y = np.zeros(M, complex)
    np.add.at(Y, (k - k0) % M, 2.0 * X[k] * _flat_mask(d, half) / n)
    t = np.arange(M) / (2 * half)
    return t, np.fft.ifft(Y) * M * np.exp(2j * np.pi * (k0 / T - f) * t)


def _neighbours(Q, Ts, P, T, f, half, maxn):
    """Frequencies (Hz) of up to ``maxn`` neighbouring peaks inside the band f ± half: found in ``Q`` (bin spacing
    1/Ts), their frequencies then interpolated in ``P`` (bin spacing 1/T). A neighbour is more than NB_MIN_OFFSET
    from the line and from every other neighbour, also after the interpolation. The search skips the line's
    own Hann main lobe and first sidelobes (±4 bins of Q), which reach beyond NB_MIN_OFFSET when Ts < 200 s."""
    k0 = _line_bin(Q, Ts, f)
    hw = int(0.95 * half * Ts)
    lo = max(k0 - hw, 0)
    seg = Q[lo:k0 + hw + 1]
    off = (np.arange(lo, lo + len(seg)) - k0) / Ts
    cand = np.flatnonzero((np.abs(off) > max(NB_MIN_OFFSET, 4 / Ts)) & (seg > NB_MIN_POWER * Q[k0]))
    chosen: list[float] = []
    for i in cand[np.argsort(seg[cand])[::-1]]:
        if len(chosen) >= maxn:
            break
        if all(abs(off[i] - o) > NB_MIN_OFFSET for o in chosen):
            chosen.append(off[i])
    r = int(np.ceil(T / Ts))
    out = []
    for o in chosen:
        k = int(round((k0 / Ts + o) * T))
        k = k - r + int(np.argmax(P[k - r:k + r + 1]))
        fn = _interp_peak(P, k) / T
        if all(abs(fn - o) > NB_MIN_OFFSET for o in (f, *out)):
            out.append(fn)
    return out


def _lowpass(g, dt, fc):
    """Zero-phase FFT low-pass: flat to fc, cos^2 taper to 0 at 1.5 fc; reflect-padded against wrap-around."""
    n = len(g)
    y = np.concatenate([g[::-1], g, g[::-1]])
    nu = np.fft.rfftfreq(len(y), dt)
    H = np.cos(np.pi / 2 * np.clip((nu - fc) / (0.5 * fc), 0, 1)) ** 2
    return np.fft.irfft(np.fft.rfft(y) * H, len(y))[n:2 * n]


def _runs(mask):
    """[start, end) index pairs of the True runs of a boolean array."""
    e = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return e.reshape(-1, 2)


def _inpaint(t, g, ok):
    out = g.copy()
    out[~ok] = np.interp(t[~ok], t[ok], g[ok])
    return out


def _inpaint_rms(t, g, ok, i_merger, ifo):
    """rms error of linear in-painting over >= N_FAKE_GAPS fake gaps placed where g is measured. The gap length
    is that of the unmeasured run containing the merger sample (or else the longest interior unmeasured run)."""
    runs = _runs(~ok)
    interior = [(a, b) for a, b in runs if a > 0 and b < len(g)]
    L = 0
    for a, b in runs:
        if i_merger is not None and a <= i_merger < b:
            L = b - a
    if L == 0 and interior:
        L = max(b - a for a, b in interior)
    if L == 0:
        return float("nan")
    # a fake gap [s, s+L) needs measured samples s-1 .. s+L
    okc = np.concatenate(([0], np.cumsum(ok)))
    s = np.arange(1, len(g) - L)
    s = s[okc[s + L + 1] - okc[s - 1] == L + 2]
    s = np.unique(s[np.linspace(0, len(s) - 1, min(len(s), max(N_FAKE_GAPS, len(s) // L))).round().astype(int)])
    if len(s) < N_FAKE_GAPS:
        warnings.warn(f"response {ifo}: room for only {len(s)} fake gaps of {L} samples (< {N_FAKE_GAPS}); "
                      f"inpaint_rms set to nan")
        return float("nan")
    err = []
    for i in s:
        j = np.arange(i, i + L)
        err.append(np.interp(t[j], t[[i - 1, i + L]], g[[i - 1, i + L]]) - g[j])
    return float(np.sqrt(np.mean(np.concatenate(err) ** 2)))


class ResponseComponent(Component):
    name = "response"
    version = "1.1"
    kind = "noise"
    requires = ()

    @classmethod
    def default_settings(cls) -> dict:
        return {
            # nominal frequencies of strong, isolated violin modes (Hz); the default candidates
            "reference_lines": {"H1": (991.75, 995.65, 998.81, 1472.45, 1484.08),
                                "L1": (499.60, 503.11, 1012.25, 1014.73, 1017.81)},
            "candidate_lines": {},          # optional per-ifo further candidates (e.g. from the O1 census)
            "n_reference": 5,               # strongest isolated candidates used in this segment
            "lowpass_hz": {"H1": 0.03, "L1": 0.12},
            "halfwidth": 0.5,               # Hz; baseband half-width, g sampled every 1/(2 halfwidth) s
            "envelope_order": 6,            # Legendre order of each reference line's own envelope
            "max_neighbours": 4,            # neighbouring lines fitted jointly inside each band
            "fade": 0.5,                    # s, ramp next to protected samples
            "min_line_snr": 20.0,           # peak SNR below which a candidate is dropped (with a warning)
            # reference_lines may also be "census" (or per ifo): the census_candidates strongest census lines of
            # this segment in CENSUS_REGIONS (resonance census rule, unprotected 64 s segments only)
            "census_candidates": 20,
            # sanity check: a g with rms above this over its measured samples is unphysical (the detector gain
            # wobbles by < 1 %): warn and set g = 0
            "max_g_rms": 0.10,
        }

    def footprint(self, ifo: str) -> Footprint:
        return Footprint(bands=())

    def fit(self, segment: Segment, previous=None, context=None) -> ResponseState:
        """Estimate g for one detector; ``previous`` (fixed per run) is returned unchanged. Without an event the
        merger is taken to be the centre of the first protected interval."""
        if previous is not None:
            return previous
        prot = [m for m in segment.masks if m.purpose == "protected"]
        gps = 0.5 * (prot[0].start + prot[0].end) if prot else None
        return self._estimate(segment, gps)

    def fit_event(self, event: Event, previous: dict | None = None, context: dict | None = None) -> dict:
        if previous is not None:
            return previous
        return {ifo: self._estimate(seg, event.gps) for ifo, seg in event.segments.items()}

    def template(self, state: ResponseState, segment: Segment) -> np.ndarray:
        return np.zeros(segment.n, dtype=np.float64)

    def _census_lines(self, x, w, fs, P, T):
        """The census_candidates strongest census lines in CENSUS_REGIONS: per census band (decreasing excess), the
        frequency of the largest bin of ``P`` inside it."""
        from overtone.models.resonance.census import census
        c = census(x, w, fs, [r for r in CENSUS_REGIONS if r[1] < fs / 2])
        out = []
        for b in sorted(c.bands, key=lambda b: -b.excess)[:self.settings["census_candidates"]]:
            lo, hi = int(np.ceil(b.lo * T)), int(np.floor(b.hi * T))
            out.append((lo + int(np.argmax(P[lo:hi + 1]))) / T)
        return out

    def _select(self, P, T, Q, Ts, ifo, census_lines=()):
        """Refine every candidate in ``P``; drop the weak ones (peak SNR in ``Q``); keep the strongest isolated
        n_reference. Returns (refined frequencies, dropped nominal ``reference_lines``); weak ``candidate_lines``
        are skipped silently (the census lists many modes that are absent in a given hour)."""
        s = self.settings
        refs = _per_ifo(s["reference_lines"], ifo)
        refs = list(census_lines) if refs == "census" else list(refs or ())
        cands = refs + list(_per_ifo(s["candidate_lines"], ifo) or ())
        hw = int(_per_ifo(s["halfwidth"], ifo, "halfwidth") * Ts)
        found, dropped = [], []
        for f0 in dict.fromkeys(cands):
            f, _ = _refine(P, T, f0)
            snr = _peak_snr(Q, Ts, f)
            if snr < s["min_line_snr"]:
                if f0 in refs:
                    dropped.append(f0)
                continue
            # isolated: no bin in its band (outside ±NB_MIN_OFFSET) is as strong as the line
            k = _line_bin(Q, Ts, f)
            lo = max(k - hw, 0)
            band = Q[lo:k + hw + 1]
            far = np.abs(np.arange(lo, lo + len(band)) - k) / Ts > NB_MIN_OFFSET
            if (band[far] >= Q[k]).any() or any(abs(f - g) < 1 / T for g, _ in found):
                continue
            found.append((f, snr))
        found.sort(key=lambda r: -r[1])
        return [f for f, _ in found[:s["n_reference"]]], dropped

    def _estimate(self, segment: Segment, gps: float | None) -> ResponseState:
        s, ifo, fs = self.settings, segment.ifo, segment.fs
        half, K, n, T = _per_ifo(s["halfwidth"], ifo, "halfwidth"), s["envelope_order"], segment.n, segment.duration
        lowpass = _per_ifo(s["lowpass_hz"], ifo, "lowpass_hz")
        x, w = fade_gaps(segment.data, segment.fit_mask(), fs, s["fade"])
        x = np.where(w > 0, x, 0.0)                      # exact zeros: nothing of the protected samples is left
        x = x - x.mean()
        X = np.fft.rfft(x)
        P = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
        # line strength and neighbours are judged on the longest stretch without faded samples: a hole in the
        # data spreads every strong line over ~1/(hole length), which would pass for noise floor and neighbours
        i0, i1 = max(_runs(w == 1), key=lambda r: r[1] - r[0], default=(0, n))
        Q, Ts = np.abs(np.fft.rfft(x[i0:i1] * np.hanning(i1 - i0))) ** 2, (i1 - i0) / fs
        census_lines = ()
        if _per_ifo(s["reference_lines"], ifo) == "census":
            census_lines = self._census_lines(x, w, fs, P, T)
            if not census_lines:
                warnings.warn(f"response {ifo}: the census found no line in {CENSUS_REGIONS}")
        refs, dropped = self._select(P, T, Q, Ts, ifo, census_lines)
        if _per_ifo(s["reference_lines"], ifo) == "census":
            dropped = []                                 # census candidates are skipped silently

        dt = 1 / (2 * half)
        t = np.arange(int(round(2 * half * T))) * dt
        # a grid sample is measured if its baseband kernel (± pad) avoids the segment ends and faded samples
        pad = 3.0 / half + 1.0
        ok = (t > pad) & (t < T - pad)
        for a, b in _runs(w < 1):
            ok &= ~((t > a / fs - pad) & (t < b / fs + pad))
        t_m = None if gps is None else gps - segment.t0
        if not refs or not ok.any():
            why = "no reference line passed min_line_snr" if not refs else "no measured samples"
            warnings.warn(f"response {ifo}: no usable reference line ({why}; dropped: "
                          f"{', '.join(f'{f:.2f}' for f in dropped) or 'none'} Hz); g set to 0")
            return ResponseState(t, np.zeros(len(t)), np.zeros(len(t), bool), (), float("nan"),
                                 0.0, float("nan"), lowpass)
        if dropped:
            warnings.warn(f"response {ifo}: reference line(s) {', '.join(f'{f:.2f}' for f in dropped)} Hz below "
                          f"min_line_snr={s['min_line_snr']}; not used")

        u = 2 * t / T - 1
        V = legendre.legvander(u, K)
        Vn = legendre.legvander(u, NB_ORDER)
        M = []
        for f in refs:
            _, z = _baseband(X, n, T, f, half)
            nb = _neighbours(Q, Ts, P, T, f, half, s["max_neighbours"])
            A = np.hstack([V] + [Vn * np.exp(2j * np.pi * (fn - f) * t)[:, None] for fn in nb])
            c = np.linalg.lstsq(A[ok], z[ok], rcond=None)[0]
            env, other = V @ c[:K + 1], A[:, K + 1:] @ c[K + 1:]
            with np.errstate(divide="ignore", invalid="ignore"):
                M.append(((z - other) / env).real - 1)
        g0 = _inpaint(t, np.mean(M, axis=0), ok)
        g = _inpaint(t, _lowpass(g0, dt, lowpass), ok)
        i_m = None if t_m is None else int(np.clip(round(t_m / dt), 0, len(t) - 1))
        g_rms = float(np.sqrt(np.mean(g[ok] ** 2)))
        if not np.isfinite(g_rms) or g_rms > s["max_g_rms"]:
            warnings.warn(f"response {ifo}: g has rms {g_rms:.3g} > max_g_rms={s['max_g_rms']} (unphysical; reference "
                          f"lines {', '.join(f'{f:.2f}' for f in refs)} Hz); g set to 0")
            return ResponseState(t, np.zeros(len(t)), np.zeros(len(t), bool), (), float("nan"),
                                 0.0, float("nan"), lowpass)
        rms = _inpaint_rms(t, g, ok, i_m, ifo)
        g_m = float(np.interp(t_m, t, g)) if t_m is not None else float("nan")
        return ResponseState(t, g, ok, tuple(float(f) for f in refs), rms, g_m, rms, lowpass)


COMPONENT = ResponseComponent
