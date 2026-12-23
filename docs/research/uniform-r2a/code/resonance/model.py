"""Resonance component (prototype, research stage): narrow stochastic lines and violin modes as damped driven
oscillators. Each configured band is demodulated to a complex envelope (root-raised-cosine, white noise stays
white), its modes are complex AR(1) states (Lorentzian lines; optionally a coherent carrier plus a Lorentzian
pedestal at the same centre, optionally observed through the response component's gain wobble 1 + c g(t)),
hyperparameters by exact Kalman maximum likelihood, the template is the RTS-smoothed envelope.

Signal safety: protected samples (and the segment's first/last sample) are zeroed with a 0.5 s raised-cosine fade
before anything else; nothing downstream reads them, so a burst inside the window cannot change the fit. Envelope
samples within `guard` of a faded sample are missing in the Kalman (no update). Inside the window the template is
the smoother's prediction from both sides, with its variance kept in the state.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from overtone.core.component import Component, Footprint
from overtone.core.segment import Segment
from overtone.dsp import fade_gaps

from .band import FLAT, centre_bin, extract, noise_power, synth_add
from .fit import ClusterFit, build_cluster, fit_cluster, local_R, smooth


@dataclass
class BandState:
    lo: float
    hi: float
    j0: int                       # centre rfft bin
    fsd: float                    # envelope rate, Hz
    scale: float                  # sqrt(2 S) used to normalise the envelope (strain units per sqrt(Hz-eq))
    fit: ClusterFit | None
    envelope: np.ndarray | None   # smoothed h * sum_j a_j, normalised units, at fsd
    variance: np.ndarray | None   # its posterior variance (normalised units)


@dataclass
class ResonanceState:
    bands: list[BandState] = field(default_factory=list)
    n: int = 0
    fs: float = 0.0
    loglik: float = 0.0


def _fsd_for(span):
    fsd = 1.0
    while span > FLAT * fsd:
        fsd *= 2
    return fsd


def _floor_psd(X, N, fs, lo, hi, side=2.0):
    """One-sided PSD of the faded data next to the band ([lo - side, lo) and (hi, hi + side]), median / ln 2."""
    T = N / fs
    j = np.r_[np.arange(int((lo - side) * T), int(lo * T)), np.arange(int(hi * T) + 1, int((hi + side) * T) + 1)]
    j = j[(j > 0) & (j < len(X))]
    return float(np.median(2 * np.abs(X[j]) ** 2 / (fs * N)) / np.log(2))


class ResonanceComponent(Component):
    name = "resonance"
    version = "0.1"
    kind = "noise"
    requires_help = ("Put a ResponseComponent() before resonance, or use only kinds without 'g' "
                     "(ResonanceComponent({'gain_aware': False})).")

    @classmethod
    def default_settings(cls) -> dict:
        return {
            # per detector: list of (f_lo, f_hi, kind); kind in L, C, Cg, Fg, F (see fit.py). Bands must not
            # overlap a mains harmonic, a calibration line or a comb tooth (no double fitting).
            "bands": {
                "H1": ((27.25, 27.89, "L"), (28.06, 28.36, "C"), (40.65, 41.21, "L")),
                "L1": ((27.73, 28.05, "L"),),
            },
            "max_modes": 8,
            "dll": 15.0,          # log-likelihood gain to accept another mode in a band
            "fade": 0.5,          # s, raised-cosine fade at protected samples
            "guard": 8.0,         # envelope samples within guard / fsd + 1 s of a faded sample are missing
            "sweeps": 3,          # 0: fixed sinusoids; 1: greedy build of `kind`; 2+: refit (others removed)
            "gain_aware": True,   # 'g' kinds need the response component's g(t)
        }

    @property
    def requires(self) -> tuple[str, ...]:
        return ("response",) if self.settings["gain_aware"] else ()

    def _bands(self, ifo):
        b = self.settings["bands"]
        if ifo not in b:
            raise KeyError(f"resonance: no 'bands' setting for detector {ifo!r}")
        return [tuple(v) for v in b[ifo]]

    def footprint(self, ifo: str) -> Footprint:
        out = []
        for lo, hi, _ in self._bands(ifo):
            fsd = _fsd_for(hi - lo)
            fc = (lo + hi) / 2
            out.append((fc - fsd / 2 * 1.3, fc + fsd / 2 * 1.3))      # the root-raised-cosine support
        return Footprint(bands=tuple(out))

    def fit(self, segment: Segment, previous=None, context=None) -> ResonanceState:
        fs, n = segment.fs, segment.n
        T = n / fs
        ok = segment.fit_mask().copy()
        ok[0] = ok[-1] = False                    # the rfft is circular: fade the ends too
        x, w = fade_gaps(segment.data, ok, fs, self.settings["fade"])
        gt = gg = None
        response = (context or {}).get("response")
        if response is not None:
            gt, gg = np.asarray(response.t, float), np.asarray(response.g, float)
        bands = []
        for lo, hi, kind in self._bands(segment.ifo):
            if kind.endswith("g") and gt is None:
                raise ValueError(f"resonance: kind {kind!r} needs the response component's g(t)")
            fsd = _fsd_for(hi - lo)
            while abs(fsd * T - round(fsd * T)) > 1e-9:
                fsd *= 2
            bands.append([lo, hi, kind, centre_bin((lo + hi) / 2, T), fsd])
        X0 = np.fft.rfft(x)
        Z_own = [None] * len(bands)
        states = [None] * len(bands)
        tpl = None
        faded_t = np.flatnonzero(w < 1)
        for sweep in range(max(1, self.settings["sweeps"])):
            if tpl is None:
                Xw = X0
            else:                                  # others removed; own previous template in-painted
                Xw = np.fft.rfft(x - w * tpl)
            Z_all = []
            for i, (lo, hi, kind, j0, fsd) in enumerate(bands):
                X = Xw if Z_own[i] is None else Xw + Z_own[i]
                S = _floor_psd(X0, n, fs, lo, hi)
                scale = np.sqrt(2 * S)
                y = extract(X, n, fs, j0, fsd) / scale
                t = np.arange(len(y)) / fsd
                miss = self._missing(t, faded_t / fs, fsd, T)
                g = None if gt is None else np.interp(t, gt, gg)
                Rx = local_R(y, miss, fsd)
                prev = states[i].fit if states[i] is not None else None
                if sweep == 0:          # fixed sinusoids first (cannot absorb a neighbouring band's line)
                    from .fit import find_modes
                    nus, _ = find_modes(y, fsd, ~miss, T, max_modes=self.settings["max_modes"])
                    nus = nus[(nus >= lo - j0 / T) & (nus <= hi - j0 / T)]
                    f = fit_cluster(y, miss, fsd, T, nus, "F", R_expected=Rx) if len(nus) else None
                elif prev is None or prev.kind == "F":
                    f = build_cluster(y, miss, fsd, T, kind=kind, g=g if kind.endswith("g") else None,
                                      max_modes=self.settings["max_modes"], dll=self.settings["dll"], R_expected=Rx,
                                      allowed=(lo - j0 / T, hi - j0 / T))
                else:
                    lor = kind[0] in "LC"
                    f = fit_cluster(y, miss, fsd, T, prev.nu, kind, g=g if kind.endswith("g") else None,
                                    gamma0=np.maximum(prev.gamma, 1e-4) if lor else None,
                                    power0=np.maximum(prev.power, 1e-2) if lor else None, R_expected=Rx)
                if f is None:
                    states[i] = BandState(lo, hi, j0, fsd, scale, None, None, None)
                    Z_own[i] = np.zeros_like(X0)
                    continue
                s, V, ll, _ = smooth(f, y, miss, g=g)
                states[i] = BandState(lo, hi, j0, fsd, scale, f, s, V)
                Z = np.zeros_like(X0)
                synth_add(Z, s * scale, n, fs, j0, fsd)
                Z_own[i] = Z
                Z_all.append(Z)
            tpl = np.fft.irfft(np.sum(Z_all, axis=0), n) if Z_all else np.zeros(n)
        st = ResonanceState(states, n, fs)
        st.loglik = float(sum(b.fit.ll for b in states if b.fit is not None))
        return st

    def _missing(self, t, t_faded, fsd, T):
        G = self.settings["guard"] / fsd + 1.0
        miss = np.zeros(len(t), bool)
        if len(t_faded):
            # mark envelope samples within G of any faded sample (faded runs are few: merge them into intervals)
            edges = np.flatnonzero(np.diff(t_faded) > 1.5 / 4096) if len(t_faded) > 1 else np.array([], int)
            starts = np.r_[t_faded[0], t_faded[edges + 1]]
            ends = np.r_[t_faded[edges], t_faded[-1]]
            for a, b in zip(starts, ends):
                miss |= (t > a - G) & (t < b + G)
        miss |= (t < G) | (t > T - G)
        return miss

    def template(self, state: ResonanceState, segment: Segment) -> np.ndarray:
        n, fs = segment.n, segment.fs
        Z = np.zeros(n // 2 + 1, complex)
        for b in state.bands:
            if b.envelope is not None:
                synth_add(Z, b.envelope * b.scale, n, fs, b.j0, b.fsd)
        return np.fft.irfft(Z, n)


COMPONENT = ResonanceComponent
