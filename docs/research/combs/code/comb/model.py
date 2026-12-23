"""Combs: one waveform repeating with period 1/spacing, i.e. fixed sinusoids at k*spacing + offset.

Research note: docs/research/2026-12-24-combs.md. The fit is the exact epoch fold: every tooth's complex
amplitude is the least-squares (= DFT) projection at its exact frequency over the usable samples, computed for
all teeth at once with a chirp-z transform. Teeth are shrunk towards zero by their local signal-to-noise ratio
(positive-part James-Stein), which keeps the strong teeth, keeps part of the sub-threshold ones and drops noise.
A comb may carry sidebands (copies of the comb shifted by m * sideband spacing), e.g. the L1 1.9464 Hz comb.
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
    k: np.ndarray             # tooth indices kept
    amp: np.ndarray           # complex amplitudes (strain), data ~ Re[amp exp(2 pi i f_k t)], t from segment start
    snr2: np.ndarray          # |amp|^2 / local noise variance, before shrinkage


@dataclass
class CombState:
    combs: list[CombFit] = field(default_factory=list)


def _highpass(x, fs, fc, width=4.0):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    m = np.sin(np.pi / 2 * np.clip((f - (fc - width)) / width, 0, 1)) ** 2
    return np.fft.irfft(X * m, len(x))


def tooth_amplitudes(z, n_used, fs, spacing, offset, K):
    """Complex amplitude at k*spacing + offset, k = 0..K-1, of the (already zero-filled) data z."""
    A = czt(z, m=K, w=np.exp(-2j * np.pi * spacing / fs), a=np.exp(2j * np.pi * offset / fs))
    return 2 * A / n_used


class CombComponent(Component):
    name = "comb"
    version = "0.1"
    kind = "noise"

    @classmethod
    def default_settings(cls) -> dict:
        return {
            # per detector: (name, spacing Hz, offset Hz, sideband spacing Hz or None, sideband orders)
            "combs": {
                "H1": (("16Hz", 16.0, 0.0, None, ()),
                       ("8Hz-odd", 16.0, 8.0, None, ())),
                "L1": (("1Hz+0.25", 0.999974419, 0.250694, None, ()),
                       ("1.9464Hz", 1.946428155, 0.0, 0.026525, (1, 2, -1, -2)),
                       ("0.1Hz-grid", 0.1, 0.0, None, ())),
            },
            "fmin": 15.0,              # Hz, lowest tooth
            "fmax": 2000.0,            # Hz, highest tooth
            # bands never fitted (violin modes, other components' lines): (lo, hi) Hz per detector
            "exclude": {
                "H1": ((299, 304), (484, 509), (598, 607), (906, 908), (987, 1011), (1455, 1500), (1919, 1973),
                       (35.8, 36.0), (36.6, 36.8), (37.2, 37.4), (331.8, 332.0), (1083.6, 1083.8)),
                "L1": ((305, 316), (498, 518), (611, 631), (918, 920), (990, 1033), (1456, 1512), (1908, 1991),
                       (33.6, 33.8), (34.6, 34.8), (35.2, 35.4), (331.2, 331.4), (1083.0, 1083.2)),
            },
            "mains_halfwidth": 0.5,    # Hz around n*60 Hz left to the mains model (a tooth exactly at 60n is kept)
            "fade": 0.5,               # s, raised-cosine fade next to the protected window
            "highpass": 10.0,          # Hz, removes the low-frequency strain that would leak through the gap
            "min_snr2": 1.0,           # teeth with |a|^2 / noise below this are dropped (shrinkage weight 0)
        }

    def _combs(self, ifo):
        combs = self.settings["combs"]
        if ifo not in combs:
            raise KeyError(f"comb: no 'combs' setting for detector {ifo!r}")
        out = []
        for name, sp, off, sb, orders in combs[ifo]:
            out.append((name, sp, off))
            for m in orders:
                out.append((f"{name}{m:+d}sb", sp, off + m * sb))
        return out

    def footprint(self, ifo: str) -> Footprint:
        lo, hi = self.settings["fmin"], self.settings["fmax"]
        return Footprint(bands=((lo, hi),))     # sparse teeth over the band; the state lists them

    def _allowed(self, f, ifo, T):
        ok = (f >= self.settings["fmin"]) & (f <= self.settings["fmax"])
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
        x, w = fade_gaps(segment.data, segment.fit_mask(), fs, self.settings["fade"])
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

    def fit(self, segment: Segment, previous=None) -> CombState:
        z, use = self._prepare(segment)
        n_used, fs, T = int(use.sum()), segment.fs, segment.duration
        state = CombState()
        taken = np.array([])                      # tooth frequencies already claimed by an earlier comb
        for name, sp, off in self._combs(segment.ifo):
            K = int(np.floor((self.settings["fmax"] - off) / sp)) + 1
            if K < 1:
                continue
            a = tooth_amplitudes(z, n_used, fs, sp, off, K)
            null = np.array([np.abs(tooth_amplitudes(z, n_used, fs, sp, off + o / T, K)) ** 2
                             for o in NULL_OFFSETS])
            # robust to a neighbouring line in one offset, but not below the mean of the quieter offsets
            noise = np.maximum(np.median(null, 0) / np.log(2), np.sort(null, 0)[:-1].mean(0))
            f = np.arange(K) * sp + off
            ok = self._allowed(f, segment.ifo, T)
            if len(taken):
                j = np.searchsorted(taken, f).clip(1, len(taken) - 1)
                ok &= np.minimum(np.abs(f - taken[j - 1]), np.abs(f - taken[j])) > 0.5 / T
            snr2 = np.abs(a) ** 2 / noise
            keep = ok & (snr2 > self.settings["min_snr2"])
            shrink = 1 - 1 / snr2[keep]               # positive-part James-Stein weight
            k = np.nonzero(keep)[0]
            state.combs.append(CombFit(name, sp, off, k, a[keep] * shrink, snr2[keep]))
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
