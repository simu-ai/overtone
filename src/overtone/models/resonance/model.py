"""Resonance component: narrow stochastic lines and violin modes as damped driven oscillators.

Each band is demodulated to a complex envelope (root-raised-cosine: white noise stays white). Its modes are states
of an exact complex Kalman filter: a coherent carrier plus a Lorentzian pedestal (kind "C", default), a Lorentzian
("L") or a fixed sinusoid ("F"); a trailing "g" observes the band through the response component's gain wobble
1 + c g(t). Hyperparameters by maximum likelihood; the template is the smoothed carrier plus a square-root-Wiener
estimate of the stochastic part, which leaves the residual flat at the floor (no Wiener notch).

Signal safety: protected samples (and the segment's first/last sample) are zeroed with a 0.5 s raised-cosine fade
before anything else, and the census only reads fully usable Welch segments; nothing downstream reads them, so a
burst inside the window cannot change the fit. Envelope samples within `guard` of a faded sample are missing in the
Kalman fit (no update). Inside the window the template is an AR interpolation of the envelope from both sides
(v1.1; filtered by G), fitted on observed samples only: the Lorentzian smoother's prediction (v1.0) relaxes to zero
across the gap where a pedestal at the width bound stands in for a steady line. The smoother's variance is kept in
the state. `previous` is not used: a refit from scratch equals the driver's result.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from overtone.core.component import Component, Footprint
from overtone.core.segment import Segment
from overtone.dsp import fade_gaps

from .band import FLAT, centre_bin, extract, synth_add
from .census import Census, census
from .fit import ClusterFit, build_cluster, find_modes, fit_cluster, local_R, template_envelope

# violin-mode families on the LIGO test masses (~500 Hz and harmonics) and beam splitters (~300, ~600 Hz)
VIOLIN_REGIONS = ((290.0, 320.0), (480.0, 530.0), (590.0, 640.0), (950.0, 1060.0), (1440.0, 1560.0),
                  (1900.0, 2040.0))


@dataclass
class BandState:
    lo: float
    hi: float
    kind: str
    source: str                   # "setting" or "census"
    j0: int                       # centre rfft bin
    fsd: float                    # envelope rate, Hz
    scale: float                  # sqrt(2 S): strain units of one sqrt(Hz-eq) of the floor S next to the band
    fit: ClusterFit | None
    envelope: np.ndarray | None   # template envelope (normalised units, at fsd)
    variance: np.ndarray | None   # posterior variance of the smoothed envelope (normalised units)
    transfer: tuple | None        # (frequency [Hz], 1 - G) of the stochastic part; None for kind F / no fit


@dataclass
class ResonanceState:
    bands: list[BandState] = field(default_factory=list)
    n: int = 0
    fs: float = 0.0
    loglik: float = 0.0
    census: Census | None = None
    seconds: float = 0.0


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


def _fit_band(y, miss, g, fsd, T, kind, prev, sweep, allowed, max_modes, dll, miss_t=None, fill=None):
    """One band, one sweep (module level so that a process pool can run it). ``miss_t``: the missing samples of the
    template step (default ``miss``); ``fill``: the AR order of the in-gap fill (None: the smoother's prediction)."""
    Rx = local_R(y, miss, fsd, allowed)
    gk = g if kind.endswith("g") else None
    if sweep == 0:          # fixed sinusoids first (cannot absorb a neighbouring band's line)
        nus, _ = find_modes(y, fsd, ~miss, T, max_modes=max_modes)
        nus = nus[(nus >= allowed[0]) & (nus <= allowed[1])]
        f = fit_cluster(y, miss, fsd, T, nus, "F", R_expected=Rx) if len(nus) else None
    elif prev is None or prev.kind == "F":
        f = build_cluster(y, miss, fsd, T, kind=kind, g=gk, max_modes=max_modes, dll=dll, R_expected=Rx,
                          allowed=allowed)
    else:
        lor = kind[0] in "LC"
        f = fit_cluster(y, miss, fsd, T, prev.nu, kind, g=gk,
                        gamma0=np.maximum(prev.gamma, 1e-4) if lor else None,
                        power0=np.maximum(prev.power, 1e-2) if lor else None, R_expected=Rx)
    if f is None:
        return None, None, None, None
    # R at its lower bound (0.5 x the band's median white level): the white level is not identified (a pedestal
    # at its width bound has taken part of the floor). G then uses the smaller of the band's median white level
    # (biased high by a strong line's skirts) and the floor 2 Hz either side (= 1 in these units; biased high
    # inside a forest of lines)
    R_floor = min(Rx, 1.0) if f.R <= 0.5 * Rx * (1 + 1e-6) else None
    env, V, ll, tr = template_envelope(f, y, miss if miss_t is None else miss_t, g=gk, allowed=allowed,
                                       R_floor=R_floor, fill=fill)
    return f, env, V, tr


class ResonanceComponent(Component):
    name = "resonance"
    version = "1.1"
    kind = "noise"
    requires_help = ("Put a ResponseComponent() before resonance, or use only kinds without 'g' (the default 'C').")

    @classmethod
    def default_settings(cls) -> dict:
        return {
            # per detector: (f_lo, f_hi, kind); kind in C (default), L, F, Cg, Lg, Fg, or "off". These bands are not
            # checked against `exclude` (they are chosen by hand: see MODEL.md for the double-fitting checks).
            "bands": {
                "H1": ((27.25, 27.89, "C"),     # 27.42 Hz hump (>= 50 mHz wide) + 27.72 Hz line
                       (28.06, 28.36, "C"),     # 28.21 Hz
                       (40.65, 41.21, "C"),     # 40.94 + 41.01 Hz
                       (45.95, 46.25, "C"),     # 46.09 Hz
                       (59.40, 59.65, "C"),     # 59.52 Hz (inside the mains footprint; the mains model has no term there)
                       (35.60, 35.80, "C"),     # 35.707 Hz (also in L1; 0.2 Hz from the 35.9 Hz calibration line)
                       (452.74, 453.04, "C")),  # 452.89 Hz
                "L1": ((27.73, 28.05, "C"),     # 27.895 Hz
                       (19.55, 19.85, "C"),     # 19.693 Hz
                       (35.60, 35.80, "C")),    # 35.706 + 35.721 Hz
            },
            "enabled": {"H1": True, "L1": True},   # per-detector off switch
            "census": False,                 # per-run violin census (cost: see MODEL.md); or {ifo: bool}
            "census_regions": VIOLIN_REGIONS,
            "census_kind": "C",
            "census_alpha": 1e-3,            # false-alarm probability per hour over all searched bins
            "census_min_excess": 0.1,        # Hz-eq
            "census_budget": 400.0,          # cost cap, units of a single-mode 1 Hz band (see census.py)
            "census_max_span": 0.4,          # Hz; wider groups are split (keeps fsd = 1 Hz bands)
            # Hz; groups wider than this outside the violin regions (VIOLIN_REGIONS: forests of narrow modes) are
            # broadband humps of the floor, not lines, and are left alone (inf: v1.0, every group is split)
            "census_max_group": np.inf,
            # bands the census must not touch (by hand); mains harmonics 60 n +- 1 Hz always, unless "mains" is in
            # exclude_from
            "exclude": {},
            # components whose fitted states' occupied bands (Component.occupied) the census leaves alone, built
            # per run from their states (they must come earlier in the component list: they become `requires`).
            # With "mains" here the fixed mains rule below is replaced by the mains state's own bands
            "exclude_from": (),
            "mains_harmonics": 20,
            "max_modes": 8,
            "dll": 15.0,          # log-likelihood gain to accept another mode (3 parameters: p ~ 1e-6, Wilks)
            "fade": 0.5,          # s, raised-cosine fade at protected samples
            "guard": 8.0,         # envelope samples within guard / fsd + 1 s of a faded sample are missing (fit)
            # template step (v1.1): the envelope is extracted with the band's own template in-painted into the
            # faded samples (sweeps >= 1), so only template_guard / fsd + 1 s next to them is missing there, and
            # interior gaps are filled by AR interpolation with gap_fill seconds of memory (None: the v1.0
            # smoother fill and the fit's guard)
            "template_guard": 0.0,
            "gap_fill": 24.0,
            "sweeps": 3,          # 0: fixed sinusoids; 1: greedy build of the band's kind; 2+: refit (others removed)
            "workers": 1,         # processes for the band fits (results do not depend on it)
        }

    # ---- settings helpers -------------------------------------------------------------------------------
    def _per_ifo(self, key, ifo, default=None):
        v = self.settings.get(key, default)
        return v.get(ifo, default) if isinstance(v, dict) else v

    def _bands(self, ifo):
        b = self.settings["bands"]
        if ifo not in b and self._per_ifo("census", ifo, False) and not b:
            return []                     # census only (bands={}): no fixed bands for any detector
        if ifo not in b:
            raise KeyError(f"resonance: no 'bands' setting for detector {ifo!r}")
        return [tuple(v) for v in b[ifo] if v[2] != "off"]

    def _exclude(self, ifo, context=None):
        out = []
        sources = tuple(self.settings.get("exclude_from", ()) or ())
        if "mains" not in sources:
            # mains: +-1 Hz around the tracked harmonics (1-3: carrier envelope sidebands, e.g. L1 60 +- 0.22 Hz),
            # and +-(0.1 + 0.02 n) Hz around the template-only ones (their wobble is n x 10-20 mHz): a violin mode
            # 0.3 Hz from 300 Hz (H1 299.66 Hz) is not a mains line
            nmax = self.settings["mains_harmonics"]
            out += [(60.0 * k - h, 60.0 * k + h) for k in range(1, nmax + 1)
                    for h in [1.0 if k <= 3 else 0.1 + 0.02 * k]]
        out += [tuple(v) for v in self._per_ifo("exclude", ifo, ()) or ()]
        out += [(lo, hi) for lo, hi, _ in self._bands(ifo)]
        if sources:
            from overtone.core import registry
            for name in sources:
                state = (context or {}).get(name)
                if state is None:
                    raise ValueError(f"resonance: exclude_from names {name!r} but its state is not in the context")
                out += [tuple(map(float, b)) for b in registry.get(name)().occupied(state, ifo)]
        return out

    @property
    def requires(self) -> tuple[str, ...]:
        kinds = [k for bands in self.settings["bands"].values() for _, _, k in bands]
        census_on = any(self._per_ifo("census", i, False) for i in self.settings["bands"])
        out = []
        if any(k.endswith("g") for k in kinds) or (census_on and self.settings["census_kind"].endswith("g")):
            out.append("response")
        out += [n for n in (self.settings.get("exclude_from", ()) or ()) if n not in out]
        return tuple(out)

    def footprint(self, ifo: str, fs: float | None = None) -> Footprint:
        """The maximum set: each setting band's root-raised-cosine support, plus the census regions if the census
        is on (which census bands are fitted depends on the data)."""
        if not self._per_ifo("enabled", ifo, True):
            return Footprint(bands=())
        out = []
        for lo, hi, _ in self._bands(ifo):
            fsd = _fsd_for(hi - lo)
            fc = (lo + hi) / 2
            out.append((fc - fsd / 2 * 1.3, fc + fsd / 2 * 1.3))
        if self._per_ifo("census", ifo, False):
            out += [tuple(r) for r in self.settings["census_regions"]]
        if fs is not None:
            out = [(lo, min(hi, fs / 2)) for lo, hi in out if lo < fs / 2]
        return Footprint(bands=tuple(sorted(out)))

    @staticmethod
    def transfer(state: ResonanceState) -> list[dict]:
        """Where the template takes part of the data. Per fitted band: `frequency` (Hz) and `gain` = 1 - G, the
        residual's amplitude response to anything (e.g. a signal) at that frequency from the square-root-Wiener
        part (1 = untouched), averaged over the hour; plus `carriers` (Hz), the fixed-amplitude modes: a signal
        coherent at exactly that frequency over the whole hour would be taken by the carrier, a short one only in
        proportion to its duration / the hour (measured: MODEL.md)."""
        out = []
        for b in state.bands:
            if b.fit is None:
                continue
            fc = b.j0 * state.fs / state.n
            d = {"lo": b.lo, "hi": b.hi, "kind": b.kind, "source": b.source,
                 "carriers": (fc + b.fit.nu).tolist() if b.kind.rstrip("g") in ("C", "F") else []}
            if b.transfer is not None:
                nu, G = b.transfer
                d["frequency"], d["gain"] = fc + nu, 1.0 - G
            out.append(d)
        return out

    # ---- fit ----------------------------------------------------------------------------------------------
    def fit(self, segment: Segment, previous=None, context=None) -> ResonanceState:
        import time
        t_start = time.perf_counter()
        fs, n, ifo = segment.fs, segment.n, segment.ifo
        T = n / fs
        st = ResonanceState([], n, fs)
        if not self._per_ifo("enabled", ifo, True):
            return st
        ok = segment.fit_mask().copy()
        ok[0] = ok[-1] = False                    # the rfft is circular: fade the ends too
        x, w = fade_gaps(segment.data, ok, fs, self.settings["fade"])
        specs = [(lo, hi, kind, "setting") for lo, hi, kind in self._bands(ifo)]
        if self._per_ifo("census", ifo, False):
            st.census = census(x, w, fs, self.settings["census_regions"], exclude=self._exclude(ifo, context),
                               alpha=self.settings["census_alpha"], max_span=self.settings["census_max_span"],
                               min_excess=self.settings["census_min_excess"], max_modes=self.settings["max_modes"],
                               budget=self.settings["census_budget"], T=T,
                               max_group=self.settings.get("census_max_group", np.inf), forest_regions=VIOLIN_REGIONS)
            specs += [(b.lo, b.hi, self.settings["census_kind"], "census") for b in st.census.bands if b.kept]
        gt = gg = None
        response = (context or {}).get("response")
        if response is not None:
            gt, gg = np.asarray(response.t, float), np.asarray(response.g, float)
        bands = []
        for lo, hi, kind, src in specs:
            if kind.endswith("g") and gt is None:
                raise ValueError(f"resonance: kind {kind!r} needs the response component's g(t). {self.requires_help}")
            fsd = _fsd_for(hi - lo)
            while abs(fsd * T - round(fsd * T)) > 1e-9:
                fsd *= 2
            bands.append((lo, hi, kind, src, centre_bin((lo + hi) / 2, T), fsd))
        X0 = np.fft.rfft(x)
        faded_t = np.flatnonzero(w < 1) / fs
        prep = []
        for lo, hi, kind, src, j0, fsd in bands:
            S = _floor_psd(X0, n, fs, lo, hi)
            t = np.arange(int(round(fsd * T))) / fsd
            g = None if gt is None else np.interp(t, gt, gg)
            prep.append((np.sqrt(2 * S), self._missing(t, faded_t, fsd, T, fs), g,
                         self._missing(t, faded_t, fsd, T, fs, self._template_guard())))
        Z_own = [None] * len(bands)
        fits = [None] * len(bands)
        res = [None] * len(bands)
        tpl = None
        workers = int(self.settings.get("workers", 1) or 1)
        pool = ProcessPoolExecutor(workers) if workers > 1 and len(bands) > 1 else None
        try:
            for sweep in range(max(1, self.settings["sweeps"])):
                Xw = X0 if tpl is None else np.fft.rfft(x - w * tpl)     # others removed; own template in-painted
                jobs = []
                for i, (lo, hi, kind, src, j0, fsd) in enumerate(bands):
                    X = Xw if Z_own[i] is None else Xw + Z_own[i]
                    scale, miss, g, miss_t = prep[i]
                    y = extract(X, n, fs, j0, fsd) / scale
                    gap_fill = self.settings.get("gap_fill")
                    fill = None if gap_fill is None else max(2, int(round(gap_fill * fsd)))
                    # sweep 0 has no in-painted template yet: its (fixed-sinusoid) template keeps the fit's guard
                    args = (y, miss, g, fsd, T, kind, fits[i], sweep, (lo - j0 / T, hi - j0 / T),
                            self.settings["max_modes"], self.settings["dll"], miss_t if sweep else miss, fill)
                    jobs.append(pool.submit(_fit_band, *args) if pool else args)
                out = [j.result() if pool else _fit_band(*j) for j in jobs]
                Z_all = np.zeros_like(X0)
                for i, (f, env, V, tr) in enumerate(out):
                    fits[i], res[i] = f, (env, V, tr)
                    Z = np.zeros_like(X0)
                    if f is not None:
                        _, _, _, _, j0, fsd = bands[i]
                        synth_add(Z, env * prep[i][0], n, fs, j0, fsd)
                    Z_own[i] = Z
                    Z_all += Z
                tpl = np.fft.irfft(Z_all, n)
        finally:
            if pool is not None:
                pool.shutdown()
        for i, (lo, hi, kind, src, j0, fsd) in enumerate(bands):
            env, V, tr = res[i]
            st.bands.append(BandState(lo, hi, kind, src, j0, fsd, prep[i][0], fits[i], env, V, tr))
        st.loglik = float(sum(b.fit.ll for b in st.bands if b.fit is not None))
        st.seconds = time.perf_counter() - t_start
        return st

    def _template_guard(self):
        """The template step's guard (envelope samples): template_guard, or the fit's guard in v1.0 mode."""
        if self.settings.get("gap_fill") is None:
            return self.settings["guard"]
        return self.settings.get("template_guard", self.settings["guard"])

    def _missing(self, t, t_faded, fsd, T, fs, guard=None):
        G = (self.settings["guard"] if guard is None else guard) / fsd + 1.0
        miss = np.zeros(len(t), bool)
        if len(t_faded):
            # faded samples form a few runs: merge them into intervals, then mark envelope samples within G
            edges = np.flatnonzero(np.diff(t_faded) > 1.5 / fs) if len(t_faded) > 1 else np.array([], int)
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
