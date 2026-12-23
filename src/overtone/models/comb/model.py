"""Combs: one waveform repeating with period 1/spacing, i.e. fixed sinusoids at k*spacing + offset.

Research note: docs/research/2026-12-24-combs.md. The fit is the exact epoch fold: every tooth's complex
amplitude is the least-squares (= DFT) projection at its exact frequency over the usable samples, computed for
all teeth at once with a chirp-z transform. Teeth are shrunk towards zero by their local signal-to-noise ratio
(positive-part James-Stein), which keeps the strong teeth, keeps part of the sub-threshold ones and drops noise.

Presence is tested, not assumed: a comb (or one of its sidebands) contributes only if at least
``min_sig_teeth`` of its allowed teeth pass a Bonferroni threshold against the local noise, and more than in
any of its rigidly shifted copies; or if its stacked excess sum(snr2 - 1) beats all shifted copies by a robust
z of ``stack_z`` (many weak teeth, e.g. the H1 odd 8 Hz teeth). A sideband also needs its main comb. Several O1 combs come
and go between hours (docs/research/2026-12-24-o1-census.md), so the candidate list is a prior, not a model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import czt

from overtone.core.component import Component, Footprint
from overtone.core.segment import Segment
from overtone.dsp import fade_gaps

# local noise per tooth: the same comb shifted rigidly by these many 1/T bins (integer: orthogonal on the hour)
NULL_OFFSETS = (-23, -19, -17, -13, -11, -7, 7, 11, 13, 17, 19, 23)


@dataclass
class CombFit:
    name: str
    spacing: float            # Hz
    offset: float             # Hz (tooth k sits at k*spacing + offset)
    k: np.ndarray             # tooth indices kept (empty if the comb is absent)
    amp: np.ndarray           # complex amplitudes (strain), data ~ Re[amp exp(2 pi i f_k t)], t from segment start
    snr2: np.ndarray          # |amp|^2 / local noise variance, before shrinkage
    present: bool = True      # presence test passed
    n_allowed: int = 0        # teeth the comb may use (band, exclusions, not taken by an earlier comb)
    n_sig: int = 0            # allowed teeth above the Bonferroni threshold
    n_null: int = 0           # the most such teeth in any rigidly shifted copy of the comb
    stack_z: float = 0.0      # sum(snr2 - 1) over allowed teeth, robust z against the shifted copies
    threshold: float = 0.0    # that threshold on snr2


@dataclass
class CombState:
    combs: list[CombFit] = field(default_factory=list)


def _highpass(x, fs, fc, width=4.0):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    m = np.sin(np.pi / 2 * np.clip((f - (fc - width)) / width, 0, 1)) ** 2
    return np.fft.irfft(X * m, len(x))


def tooth_amplitudes(z, n_used, fs, spacing, offset, K, q=1):
    """Complex amplitude at k*spacing + offset, k = 0..K-1, of the zero-filled data z (z may be a band-limited
    copy decimated by q, whose samples then each stand for q original samples)."""
    A = czt(z, m=K, w=np.exp(-2j * np.pi * spacing / fs), a=np.exp(2j * np.pi * offset / fs))
    return 2 * q * A / n_used


def _noise(null):
    """Local noise variance per tooth from the shifted copies: the median (exponential: / ln 2), but not below
    the mean of all but the loudest copy (robust to one neighbouring line)."""
    return np.maximum(np.median(null, 0) / np.log(2), np.sort(null, 0)[:-1].mean(0))


class _Decimator:
    """Band-limited, decimated copies of the prepared data, made from one FFT and cached per factor. Exact for
    the teeth up to small leakage from beyond the cut (the cut is >= `margin` Hz above the highest tooth)."""

    def __init__(self, z, fs):
        self.z, self.fs, self.n = z, fs, len(z)
        self._X = None
        self._cache = {}

    def get(self, fmax, margin=10.0):
        q = 1
        while self.n % (2 * q) == 0 and self.fs / (4 * q) >= fmax + margin:
            q *= 2
        if q == 1:
            return self.z, self.fs, 1
        if q not in self._cache:
            if self._X is None:
                self._X = np.fft.rfft(self.z)
            m = self.n // q
            self._cache[q] = np.fft.irfft(self._X[:m // 2 + 1], m) / q
        return self._cache[q], self.fs / q, q


def _comb_spec(c):
    """Normalise a comb setting: dict or legacy tuple (name, spacing, offset, sb_spacing, sb_orders)."""
    if isinstance(c, dict):
        d = dict(c)
    else:
        name, sp, off, sb, orders = c[:5]
        d = dict(name=name, spacing=sp, offset=off, sideband_spacing=sb, sideband_orders=orders)
    d.setdefault("offset", 0.0)
    d.setdefault("sideband_spacing", None)
    d.setdefault("sideband_orders", ())
    d.setdefault("fmin", None)
    d.setdefault("fmax", None)
    d.setdefault("lattice", None)        # (g1, g2) Hz: only teeth at a*g1 + b*g2 with integers a, b >= 0
    d.setdefault("select", "shrink")     # "shrink": all teeth, James-Stein shrunk; "significant": only teeth
    return d                             # above the presence threshold (shrunk)


def lattice_mask(f, gens, tol):
    """True where f = a*g1 + b*g2 (within tol Hz) for integers a, b >= 0."""
    g1, g2 = gens
    ok = np.zeros(len(f), bool)
    for a in range(int(np.max(f, initial=0) / g1) + 1):
        r = (f - a * g1) / g2
        ok |= (r > -0.5) & (np.abs(r - np.rint(r)) * g2 < tol)
    return ok


class CombComponent(Component):
    name = "comb"
    version = "0.2"
    kind = "noise"

    @classmethod
    def default_settings(cls) -> dict:
        return {
            # candidate combs per detector (a prior: each is tested for presence in every segment).
            # fmin/fmax per comb: fold only where the comb lives (cross-validated, see the research note).
            "combs": {
                "H1": (
                    dict(name="16Hz", spacing=16.0, offset=0.0, fmax=2000.0),
                    dict(name="8Hz-odd", spacing=16.0, offset=8.0, fmax=2000.0),
                    # census candidate (timing LEDs; weak in GW150914, 30 teeth in GW151226): band as in the census
                    dict(name="1Hz+0.5", spacing=1.0, offset=0.5, fmax=300.0),
                ),
                "L1": (
                    dict(name="1Hz+0.25", spacing=0.999974419, offset=0.250694, fmax=60.0),
                    dict(name="1.9464Hz", spacing=1.946428155, offset=0.0, fmax=60.0,
                         sideband_spacing=0.026525, sideband_orders=(1, 2, -1)),   # -2: marginal, dropped
                    # OMC-dither family: one-sided lattice a*22.7 + b*25.6 Hz (a, b >= 0) on the 0.1 Hz grid
                    dict(name="0.1Hz-grid", spacing=0.1, offset=0.0, fmax=2000.0, lattice=(22.7, 25.6),
                         select="significant"),
                    # census candidate (GW151226 only; teeth n = 2, 3, 5, 6, 7 seen at 1/64 Hz resolution)
                    dict(name="11.985Hz", spacing=11.98486, offset=0.0, fmax=100.0),
                ),
            },
            "fmin": 15.0,              # Hz, default lowest tooth
            "fmax": 2000.0,            # Hz, default highest tooth
            # bands never fitted: violin modes, and +-10 mHz around calibration lines (narrow: a comb tooth
            # 50 mHz from a calibration line, e.g. L1 35.2498 Hz next to 35.3 Hz, is a real tooth)
            "exclude": {
                "H1": ((299, 304), (484, 509), (598, 607), (906, 908), (987, 1011), (1455, 1500), (1919, 1973),
                       (35.89, 35.91), (36.69, 36.71), (37.29, 37.31), (331.89, 331.91), (1083.69, 1083.71)),
                "L1": ((305, 316), (498, 518), (611, 631), (918, 920), (990, 1033), (1456, 1512), (1908, 1991),
                       (33.69, 33.71), (34.69, 34.71), (35.29, 35.31), (331.29, 331.31), (1083.09, 1083.11)),
            },
            "mains_halfwidth": 0.5,    # Hz around n*60 Hz left to the mains model (a tooth exactly at 60n is kept)
            "fade": 0.5,               # s, raised-cosine fade next to the protected window
            "highpass": 10.0,          # Hz, removes the low-frequency strain that would leak through the gap
            "min_snr2": 1.0,           # teeth with |a|^2 / noise below this are dropped (shrinkage weight 0)
            "presence_p": 0.01,        # per-comb false-alarm probability of one tooth passing (Bonferroni)
            "min_sig_teeth": 2,        # present if at least this many teeth pass (and more than in any shifted copy)
            "stack_z": 6.0,            # or if its stacked excess beats every shifted copy by this robust z
            "footprint_halfwidth": 0.05,   # Hz around each possible tooth in the footprint
            "decimate": True,          # fit low-fmax combs on a band-limited decimated copy (same answer, faster)
        }

    def _combs(self, ifo):
        combs = self.settings["combs"]
        if ifo not in combs:
            raise KeyError(f"comb: no 'combs' setting for detector {ifo!r}")
        out = []
        for c in map(_comb_spec, combs[ifo]):
            lo = self.settings["fmin"] if c["fmin"] is None else c["fmin"]
            hi = self.settings["fmax"] if c["fmax"] is None else c["fmax"]
            extra = dict(lattice=c["lattice"], select=c["select"])
            out.append((c["name"], c["spacing"], c["offset"], lo, hi, None, extra))
            for m in c["sideband_orders"]:
                out.append((f"{c['name']}{m:+d}sb", c["spacing"], c["offset"] + m * c["sideband_spacing"], lo, hi,
                            c["name"], extra))
        return out

    def footprint(self, ifo: str, fs: float | None = None) -> Footprint:
        """The maximum set: +-``footprint_halfwidth`` Hz around every tooth any candidate comb (and sideband) may
        fit, i.e. inside its band, on its lattice, outside the ``exclude`` bands and the mains bands (a tooth
        exactly at n*60 Hz is kept). Which teeth are kept depends on the fit. Overlapping bands are merged; with
        ``fs`` given, teeth at or above Nyquist are dropped."""
        h = self.settings["footprint_halfwidth"]
        f_all = []
        for _, sp, off, lo, hi, _, extra in self._combs(ifo):
            if fs is not None:
                hi = min(hi, fs / 2 - h)
            K = int(np.floor((hi - off) / sp)) + 1
            if K < 1:
                continue
            f = np.arange(K) * sp + off
            ok = self._allowed(f, ifo, 1e6, lo, hi)           # T = 1e6 s: "exactly at n*60 Hz" to 0.5 uHz
            if extra["lattice"] is not None:
                ok &= lattice_mask(f, extra["lattice"], 1e-6)
            f_all.append(f[ok])
        f = np.sort(np.concatenate(f_all)) if f_all else np.array([])
        bands = []
        for x in f:
            if bands and x - h <= bands[-1][1]:
                bands[-1][1] = x + h
            else:
                bands.append([x - h, x + h])
        return Footprint(bands=tuple((float(a), float(b)) for a, b in bands))

    def _allowed(self, f, ifo, T, lo, hi):
        ok = (f >= lo) & (f <= hi)
        for a, b in self.settings["exclude"].get(ifo, ()):
            ok &= ~((f > a) & (f < b))
        h = self.settings["mains_halfwidth"]
        # teeth near n*60 Hz belong to the mains model, except a tooth exactly at n*60 Hz: the mains model fits a
        # fixed 60n Hz nuisance there and leaves it out of its template precisely so that a comb can take it
        dist = np.abs(f - 60.0 * np.rint(f / 60.0))
        ok &= (dist > h) | (dist < 0.5 / T)
        return ok

    def _prepare(self, segment: Segment):
        """Zero the protected samples (before any filtering), fade the usable samples next to them, taper the
        ends, high-pass. Returns the data and the samples used (full weight only)."""
        fs = segment.fs
        ok = segment.fit_mask()
        # protected samples are replaced by zeros before anything else touches the data
        x, w = fade_gaps(np.where(ok, segment.data, 0.0), ok, fs, self.settings["fade"])
        r = int(2 * fs)
        ramp = 0.5 * (1 - np.cos(np.pi * np.arange(r) / r))
        x = x.copy()
        x[:r] *= ramp
        x[-r:] *= ramp[::-1]
        x = _highpass(x, fs, self.settings["highpass"])
        use = w == 1.0
        use[:2 * r] = False
        use[-2 * r:] = False
        return np.where(use, x, 0.0), use

    def fit(self, segment: Segment, previous=None, context=None) -> CombState:
        z, use = self._prepare(segment)
        n_used, fs, T = int(use.sum()), segment.fs, segment.duration
        dec = _Decimator(z, fs)
        state = CombState()
        present = {}
        taken = np.array([])                      # tooth frequencies already claimed by an earlier comb
        for name, sp, off, lo, hi, parent, extra in self._combs(segment.ifo):
            K = int(np.floor((hi - off) / sp)) + 1
            if K < 1:
                continue
            zz, fz, q = dec.get(hi) if self.settings["decimate"] else (z, fs, 1)
            a = tooth_amplitudes(zz, n_used, fz, sp, off, K, q)
            null = np.array([np.abs(tooth_amplitudes(zz, n_used, fz, sp, off + o / T, K, q)) ** 2
                             for o in NULL_OFFSETS])
            # robust to a neighbouring line in one offset, but not below the mean of the quieter offsets
            noise = _noise(null)
            f = np.arange(K) * sp + off
            ok = self._allowed(f, segment.ifo, T, lo, hi)
            if extra["lattice"] is not None:
                ok &= lattice_mask(f, extra["lattice"], 0.25 / T)
            if len(taken):
                j = np.searchsorted(taken, f).clip(1, len(taken) - 1)
                ok &= np.minimum(np.abs(f - taken[j - 1]), np.abs(f - taken[j])) > 0.5 / T
            snr2 = np.abs(a) ** 2 / noise
            n_ok = int(ok.sum())
            # P(tooth > thr | noise) = p / n_ok, allowing for the noise being estimated from 11-12 copies:
            # |a|^2 / noise ~ F(2, 2m) with m = 11, P(F > x) = (1 + x/m)^-m (exponential limit: log(n_ok / p))
            m = len(NULL_OFFSETS) - 1
            thr = float(m * ((max(n_ok, 1) / self.settings["presence_p"]) ** (1 / m) - 1))
            n_sig = int((ok & (snr2 > thr)).sum())
            # the same count for each rigidly shifted copy (leave-one-out noise): calibrates the test against
            # unrelated lines and non-Gaussian noise near the comb, which a fixed count cannot
            Zc = np.array([null[i] / _noise(np.delete(null, i, 0)) for i in range(len(null))])[:, ok]
            n_null = int((Zc > thr).sum(1).max())
            # stacked evidence for many weak teeth: sum(snr2 - 1) against the same sum for the shifted copies
            stack, stack_c = float(np.sum(snr2[ok] - 1)), np.sum(Zc - 1, 1)
            mad = 1.4826 * np.median(np.abs(stack_c - np.median(stack_c))) + 1e-12
            stack_z = float((stack - np.median(stack_c)) / mad)
            loud = n_sig >= self.settings["min_sig_teeth"] and n_sig > n_null
            weak = stack_z > self.settings["stack_z"] and stack > stack_c.max()
            is_present = (loud or weak) and present.get(parent, True)
            present[name] = is_present
            floor = thr if extra["select"] == "significant" else self.settings["min_snr2"]
            keep = ok & (snr2 > floor) if is_present else np.zeros(K, bool)
            shrink = 1 - 1 / snr2[keep]               # positive-part James-Stein weight
            k = np.nonzero(keep)[0]
            state.combs.append(CombFit(name, sp, off, k, a[keep] * shrink, snr2[keep], is_present, n_ok, n_sig,
                                       n_null, stack_z, thr))
            taken = np.sort(np.r_[taken, f[keep]])
        return state

    def template(self, state: CombState, segment: Segment) -> np.ndarray:
        """Each comb is a periodic waveform g(t/P) times exp(2 pi i offset t): tabulated once on an oversampled
        phase grid (inverse FFT) and interpolated linearly, so the cost is O(n) per comb, not O(n * teeth)."""
        t = segment.times
        out = np.zeros(segment.n)
        for c in state.combs:
            if len(c.k) == 0:
                continue
            kmax = int(c.k.max())
            L = int(2 ** np.ceil(np.log2(max(64, 32 * (kmax + 1)))))
            G = np.zeros(L, complex)
            G[c.k] = c.amp
            g = np.fft.ifft(G) * L
            g = np.r_[g, g[:1]]
            P = 1.0 / c.spacing
            chunk = 1 << 20
            for s in range(0, segment.n, chunk):
                tt = t[s:s + chunk]
                q = np.mod(tt / P, 1.0) * L
                j = np.minimum(q.astype(np.int64), L - 1)
                r = q - j
                v = g[j] * (1 - r) + g[j + 1] * r
                if c.offset:
                    v = v * np.exp(2j * np.pi * c.offset * tt)
                out[s:s + chunk] += np.real(v)
        return out


COMPONENT = CombComponent
