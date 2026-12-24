"""Combs: one waveform repeating with period 1/spacing, i.e. fixed sinusoids at k*spacing + offset.

Research note: docs/research/2026-12-24-combs.md. The fit is the exact epoch fold: every tooth's complex
amplitude is the least-squares (= DFT) projection at its exact frequency over the usable samples, computed for
all teeth at once: read off the FFT of the hour when the comb sits on the 1/T grid (spacing*T and offset*T
integers: exact and fast), else a chirp-z transform on a band-limited decimated copy. Teeth are shrunk towards
zero by their local signal-to-noise ratio (positive-part James-Stein), which keeps the strong teeth, keeps part
of the sub-threshold ones and drops noise. A kept tooth must also be a local peak of the hour's spectrum (no
larger DFT half a bin away), so a line just off a tooth does not leak into it.

Presence is tested, not assumed: a comb (or one of its sidebands) contributes only if at least
``min_sig_teeth`` of its allowed teeth pass a Bonferroni threshold against the local noise, and more than in
any of its rigidly shifted copies; or if its stacked excess beats all shifted copies by a robust z of
``stack_z`` (many weak teeth, e.g. the H1 odd 8 Hz teeth). The stack leaves out the loudest ``min_sig_teeth``
teeth and clips the rest at the loud-test threshold (comb and copies alike), so one unrelated line on one tooth
cannot carry it. A sideband also needs its main comb. Several O1 combs come
and go between hours (docs/research/2026-12-24-o1-census.md), so the candidate list is a prior, not a model.

A comb with ``track_phase`` set (the L1 1.9464 Hz comb) is one waveform whose timing and gain are modulated: a
periodic delay and gain over its modulation cycle (what its sidebands were) plus a slowly wandering delay
(``track.py``; research: docs/research/2026-12-24-comb-phase.md). Its presence is tested on the fixed fold first;
only a present tracked comb is refitted with the track.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import czt

from overtone.core.component import Component, Footprint
from overtone.core.segment import Segment
from overtone.dsp import fade_gaps

from . import search as _search
from . import track as _track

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
    track: dict | None = None # phase tracking (track.py): f_mod, tau_p, g_p, knot, tau_s and diagnostics; None: fixed
    track_path: str = ""      # "" (no track_phase), "fixed" (absent), "tracked", "rejected" (gain <= penalty), "no-psd"
    track_dcost: float = 0.0  # cost_fixed - cost_tracked of the tracked fit (whitened chi^2 + priors)
    track_penalty: float = 0.0  # what it had to exceed: effective track dof + 3 sqrt(2 dof)
    fmin: float | None = None # fold range (Hz) of this comb
    fmax: float | None = None


@dataclass
class CombState:
    combs: list[CombFit] = field(default_factory=list)
    searched: list | None = None   # the per-run search's candidate specs (reused by later passes); None: no search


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


def _on_grid(x, T, tol=1e-6):
    return abs(x * T - round(x * T)) < tol


class _Transform:
    """Tooth amplitudes of the prepared data z (n_used samples in use), at k*spacing + offset for k = 0..K-1, and
    the same at extra offsets (null copies, half-bin neighbours). On the 1/T grid they are read off one FFT of z by
    index (exact); off the grid, a chirp-z transform of a band-limited decimated copy (cut >= 10 Hz above the
    highest tooth)."""

    def __init__(self, z, n_used, fs, decimate=True):
        self.z, self.n_used, self.fs, self.n = z, n_used, fs, len(z)
        self.T = self.n / fs
        self.decimate = decimate
        self._X = None       # rfft(z)
        self._Xh = None      # DFT of z at the half bins j + 1/2
        self._dec = {}

    @property
    def X(self):
        if self._X is None:
            self._X = np.fft.rfft(self.z)
        return self._X

    @property
    def Xh(self):
        if self._Xh is None:
            n = np.arange(self.n)
            self._Xh = np.fft.fft(self.z * np.exp(-1j * np.pi * n / self.n))[: self.n // 2 + 1]
        return self._Xh

    def _decimated(self, fmax, margin=10.0):
        q = 1
        if self.decimate:
            while self.n % (2 * q) == 0 and self.fs / (4 * q) >= fmax + margin:
                q *= 2
        if q == 1:
            return self.z, self.fs, 1
        if q not in self._dec:
            m = self.n // q
            self._dec[q] = np.fft.irfft(self.X[:m // 2 + 1], m) / q
        return self._dec[q], self.fs / q, q

    def teeth(self, spacing, offset, K, shifts=(0.0,)):
        """Amplitudes, one row per shift (in 1/T bins; integers or halves)."""
        T = self.T
        if _on_grid(spacing, T) and _on_grid(offset, T):
            j0 = np.arange(K) * int(round(spacing * T)) + int(round(offset * T))
            last = self.n // 2
            out = []
            for s in shifts:          # integers, or halves: X(j + s) = Xh[j + s - 1/2]
                X, j = (self.X, j0 + int(s)) if float(s).is_integer() else (self.Xh, j0 + int(np.floor(s)))
                # copies past 0 Hz or Nyquist are clipped; they only serve teeth outside any allowed band
                out.append(X[np.clip(j, 0, last)])
            return 2 * np.array(out) / self.n_used
        hi = offset + (K - 1) * spacing + max(abs(s) for s in shifts) / T
        zz, fz, q = self._decimated(hi)
        return np.array([tooth_amplitudes(zz, self.n_used, fz, spacing, offset + s / T, K, q) for s in shifts])


def _noise(null):
    """Local noise variance per tooth from the shifted copies: the median (exponential: / ln 2), but not below
    the mean of all but the loudest copy (robust to one neighbouring line)."""
    return np.maximum(np.median(null, 0) / np.log(2), np.sort(null, 0)[:-1].mean(0))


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
    #                                      above the presence threshold (shrunk)
    d.setdefault("track_phase", None)    # None, True or a dict of track.DEFAULTS overrides: modulated timing
    if d["track_phase"] and d["sideband_orders"]:
        raise ValueError(f"comb {d['name']!r}: track_phase replaces the sidebands; set sideband_orders=()")
    return d


def lattice_mask(f, gens, tol):
    """True where f = a*g1 + b*g2 (within tol Hz) for integers a, b >= 0."""
    g1, g2 = gens
    ok = np.zeros(len(f), bool)
    for a in range(int(np.max(f, initial=0) / g1) + 1):
        r = (f - a * g1) / g2
        ok |= (r > -0.5) & (np.abs(r - np.rint(r)) * g2 < tol)
    return ok


def _stack(snr2, Zc, thr, n_drop):
    """Stacked evidence for many weak teeth, robust to a few loud ones: leave out the n_drop loudest teeth, clip the
    rest at the loud-test threshold, and sum (snr2 - 1); the same for every shifted copy (rows of Zc). The z uses
    the copies' robust spread, but not below sqrt(n), the sd of a sum of n unit-exponential noise teeth (12 copies
    can scatter little by chance). Returns (stack, copies' stacks, z)."""
    def total(x):
        x = np.sort(x, axis=-1)[..., :max(x.shape[-1] - n_drop, 0)]
        return np.sum(np.minimum(x, thr) - 1, axis=-1), x.shape[-1]
    stack, n = total(snr2)
    stack_c, _ = total(Zc)
    sd = max(1.4826 * np.median(np.abs(stack_c - np.median(stack_c))), np.sqrt(max(n, 1)))
    return float(stack), stack_c, float((stack - np.median(stack_c)) / sd)


class CombComponent(Component):
    name = "comb"
    version = "0.4"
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
                    # census candidate (timing LEDs, 30 teeth in GW151226); in GW150914 significant only up to 48.5 Hz
                    dict(name="1Hz+0.5", spacing=1.0, offset=0.5, fmax=50.0),
                ),
                "L1": (
                    dict(name="1Hz+0.25", spacing=0.999974419, offset=0.250694, fmax=60.0),
                    # timing wanders: a 37.70 s periodic delay/gain cycle (its former sidebands at +-m 26.525 mHz)
                    # plus a slow random-walk delay (docs/research/2026-12-24-comb-phase.md)
                    dict(name="1.9464Hz", spacing=1.946428155, offset=0.0, fmax=60.0,
                         sideband_spacing=0.026525, track_phase=dict(n_phase=32, q=1e-7, knot=4.0)),
                    # OMC-dither family: one-sided lattice a*22.7 + b*25.6 Hz (a, b >= 0) on the 0.1 Hz grid
                    dict(name="0.1Hz-grid", spacing=0.1, offset=0.0, fmax=2000.0, lattice=(22.7, 25.6),
                         select="significant"),
                    # census candidate (strong in GW151226). Spacing from a fine scan of the GW150914 lines at
                    # 23.96980 and 35.95474 Hz; teeth 2 and 3 only (fmax 40 Hz): an exact fold needs the spacing
                    # to << 1/(2 k_max T), which the census (1/64 Hz spectra) did not give for higher teeth
                    dict(name="11.985Hz", spacing=11.98490, offset=0.0, fmax=40.0),
                ),
            },
            "fmin": 15.0,              # Hz, default lowest tooth
            "fmax": 2000.0,            # Hz, default highest tooth
            # bands never fitted: violin modes, the H1 stochastic lines at 27.4-28.2 Hz, and +-10 mHz around
            # calibration lines (narrow: a comb tooth 50 mHz from a calibration line, e.g. L1 35.2498 Hz next to
            # 35.3 Hz, is a real tooth)
            "exclude": {
                "H1": ((27.4, 28.2), (299, 304), (484, 509), (598, 607), (906, 908), (987, 1011), (1455, 1500),
                       (1919, 1973),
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
            "min_separation": 3.0,     # 1/T bins: a tooth this close to one kept by an earlier comb is left to it
            "footprint_halfwidth": 0.05,   # Hz around each possible tooth in the footprint (a superset)
            "decimate": True,          # fit low-fmax combs on a band-limited decimated copy (same answer, faster)
            # per-run comb search (v0.4, search.py): None (off), or a dict of search settings (alpha, min_teeth,
            # tol, min_spacing, max_spacing, min_fill, max_combs, max_lines, select; {} = the defaults). Its candidates
            # are folded after the listed combs, from fmin to fmax of their matched lines +- one spacing, and pass the
            # same presence test; select "significant" by default (only teeth above the presence threshold: the
            # search's combs are not cross-validated). With "combs": {} the search alone proposes the candidates
            "search": None,
        }

    def _searched(self, z, use, fs, ifo):
        """Candidate combs from the per-run search on the prepared data (zeroed outside ``use``)."""
        opts = dict(self.settings["search"] or {})
        line_keys = ("alpha", "max_lines")
        lo, hi = self.settings["fmin"], min(self.settings["fmax"], fs / 2 - 1.0)
        ex = list(self.settings["exclude"].get(ifo, ()))
        h = self.settings["mains_halfwidth"]
        ex += [(60.0 * n - h, 60.0 * n + h) for n in range(1, int(hi / 60) + 2)]
        F, _ = _search.lines(z, use, fs, lo, hi, exclude=ex, **{k: opts[k] for k in line_keys if k in opts})
        cands = _search.search(F, **{k: v for k, v in opts.items() if k not in line_keys})
        extra = dict(lattice=None, select=opts.get("select", "significant"), track=None)
        T = len(z) / fs
        out = []
        for i, c in enumerate(cands):
            f_lo, f_hi = max(lo, c.fmin - c.spacing), min(hi, c.fmax + c.spacing)
            sp, off = c.spacing, c.offset
            # snap to the 1/T grid where that moves the highest tooth by < 0.1 / T (the fold's precision rule):
            # the teeth are then read off the hour's FFT (exact, fast) instead of a chirp-z transform
            k_max = f_hi / sp
            sp_g, off_g = round(sp * T) / T, round(off * T) / T
            if sp_g > 0 and abs(sp_g - sp) * k_max + abs(off_g - off) < 0.1 / T:
                sp, off = sp_g, off_g
            out.append((f"search{i}:{sp:.6f}+{off:.4f}", sp, off, f_lo, f_hi, None, extra))
        return out

    def _combs(self, ifo):
        combs = self.settings["combs"]
        if ifo not in combs and self.settings.get("search") is not None:
            return []
        if ifo not in combs:
            raise KeyError(f"comb: no 'combs' setting for detector {ifo!r}")
        out = []
        for c in map(_comb_spec, combs[ifo]):
            lo = self.settings["fmin"] if c["fmin"] is None else c["fmin"]
            hi = self.settings["fmax"] if c["fmax"] is None else c["fmax"]
            extra = dict(lattice=c["lattice"], select=c["select"],
                         track=_track.settings(c["track_phase"], c["sideband_spacing"]))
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
        h0 = self.settings["footprint_halfwidth"]
        f_all, h_all = [], []
        if self.settings.get("search") is not None:          # searched teeth may be anywhere in the band
            return Footprint(bands=((self.settings["fmin"] - h0,
                                     self.settings["fmax"] if fs is None else min(self.settings["fmax"], fs / 2)),))
        for _, sp, off, lo, hi, _, extra in self._combs(ifo):
            # a tracked comb's teeth are spread by its timing modulation
            h = max(h0, extra["track"]["halfwidth"]) if extra["track"] else h0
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
            h_all.append(np.full(int(ok.sum()), h))
        f = np.concatenate(f_all) if f_all else np.array([])
        hw = np.concatenate(h_all) if h_all else np.array([])
        bands = []
        for a, b in sorted(zip(f - hw, f + hw)):
            if bands and a <= bands[-1][1]:
                bands[-1][1] = max(bands[-1][1], b)
            else:
                bands.append([a, b])
        return Footprint(bands=tuple((float(a), float(b)) for a, b in bands))

    def occupied(self, state: CombState, ifo: str) -> tuple[tuple[float, float], ...]:
        """+-footprint_halfwidth Hz around every tooth of a present comb in its fold range (kept or not: which teeth
        pass the selection may change between passes, the comb's claim on them should not; a tracked comb: its
        timing-modulation halfwidth), overlaps merged. States without a fold range: the kept teeth."""
        h0 = self.settings["footprint_halfwidth"]
        lo_hi = []
        for c in state.combs:
            if not c.present or len(c.k) == 0:
                continue
            h = max(h0, c.track.get("halfwidth", _track.DEFAULTS["halfwidth"])) if c.track else h0
            if getattr(c, "fmin", None) is not None:
                k = np.arange(np.ceil((c.fmin - c.offset) / c.spacing), np.floor((c.fmax - c.offset) / c.spacing) + 1)
                f = k[k >= 0] * c.spacing + c.offset
            else:
                f = np.asarray(c.k) * c.spacing + c.offset
            lo_hi += list(zip(f - h, f + h))
        bands = []
        for a, b in sorted(lo_hi):
            if bands and a <= bands[-1][1]:
                bands[-1][1] = max(bands[-1][1], b)
            else:
                bands.append([a, b])
        return tuple((float(a), float(b)) for a, b in bands)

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

    def _prepare(self, segment: Segment, zero: bool = True):
        """Zero the protected samples (before any filtering), fade the usable samples next to them, taper the
        ends, high-pass. Returns the data and the samples used (full weight only). With zero=False the faded
        samples next to the gaps are kept (smooth edges, for filtering: a tracked comb whitens the data); the
        protected samples are zero either way, from before the high-pass."""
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
        return (np.where(use, x, 0.0) if zero else x), use

    def fit(self, segment: Segment, previous=None, context=None) -> CombState:
        xf, use = self._prepare(segment, zero=False)
        z = np.where(use, xf, 0.0)
        n_used, fs, T = int(use.sum()), segment.fs, segment.duration
        tr = _Transform(z, n_used, fs, self.settings["decimate"])
        tr_faded = None                           # smooth-edged copy, for tracked combs (made when needed)
        state = CombState()
        present = {}
        taken = np.array([])                      # tooth frequencies already claimed by an earlier comb
        sep = self.settings["min_separation"] / T
        n_drop = self.settings["min_sig_teeth"]
        specs = self._combs(segment.ifo)
        if self.settings.get("search") is not None:
            # the search runs once per run (first pass); later passes fold the same candidates, so that lines the
            # other components take in later passes do not change which combs are tried (backfitting converges)
            searched = getattr(previous, "searched", None)
            if searched is None:
                searched = self._searched(z, use, fs, segment.ifo)
            state.searched = searched
            specs = specs + list(searched)
        for name, sp, off, lo, hi, parent, extra in specs:
            K = int(np.floor((hi - off) / sp)) + 1
            if K < 1:
                continue
            rows = tr.teeth(sp, off, K, (0.0, -0.5, 0.5) + NULL_OFFSETS)
            a, a_lo, a_hi = rows[0], rows[1], rows[2]
            null = np.abs(rows[3:]) ** 2
            # robust to a neighbouring line in one offset, but not below the mean of the quieter offsets
            noise = _noise(null)
            f = np.arange(K) * sp + off
            ok = self._allowed(f, segment.ifo, T, lo, hi)
            if extra["lattice"] is not None:
                ok &= lattice_mask(f, extra["lattice"], 0.25 / T)
            if len(taken):
                # a tooth within min_separation/T of one an earlier comb kept would share its power (the DFTs of
                # sinusoids 1-3 bins apart are not orthogonal over the used samples): leave it to that comb
                j = np.searchsorted(taken, f).clip(1, len(taken) - 1)
                ok &= np.minimum(np.abs(f - taken[j - 1]), np.abs(f - taken[j])) > sep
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
            stack, stack_c, stack_z = _stack(snr2[ok], Zc, thr, n_drop)
            loud = n_sig >= self.settings["min_sig_teeth"] and n_sig > n_null
            weak = stack_z > self.settings["stack_z"] and stack > stack_c.max()
            is_present = (loud or weak) and present.get(parent, True)
            present[name] = is_present
            floor = thr if extra["select"] == "significant" else self.settings["min_snr2"]
            keep = ok & (snr2 > floor) if is_present else np.zeros(K, bool)
            # a kept tooth must be a local peak of the hour's spectrum: if the DFT half a bin away is larger, the
            # power belongs to a line off the tooth (leakage), not to the comb
            peak = np.abs(a) ** 2 >= np.maximum(np.abs(a_lo) ** 2, np.abs(a_hi) ** 2)
            keep &= peak
            trk, path, dcost, penalty = None, ("fixed" if extra["track"] else ""), 0.0, 0.0
            if extra["track"] and is_present:
                # modulated timing (presence was tested on the fixed fold above): refit all allowed teeth with a
                # tracked delay and gain, on data whitened in the comb's band so that the common delay weights the
                # teeth by their SNR. The data are filtered from the faded, not the zeroed, copy: a hard edge at
                # the end of each fade would ring into the usable samples (the protected samples are zero in both)
                if tr_faded is None:
                    tr_faded = _Transform(xf, n_used, fs, self.settings["decimate"])
                xz, fz, q = tr_faded._decimated(hi + 3.0)
                use_z = use if q == 1 else use.reshape(-1, q).all(1)
                kk = np.nonzero(ok)[0]
                try:
                    zw, uw, fw, Wk = _track.whiten(xz, use_z, fz, lo, hi, f[kk])
                except ValueError as e:                 # too little clean data for the noise spectrum
                    warnings.warn(f"comb {name}: {e}; keeping the fixed fold", RuntimeWarning, stacklevel=2)
                    path = "no-psd"
                else:
                    a_t, fitted = _track.fit(zw, uw, fw, 2 * np.pi * f[kk], T, extra["track"])
                    dcost, penalty = fitted["cost_fixed"] - fitted["cost_tracked"], fitted["penalty"]
                    # accept the track only if it lowers the misfit by more than its effective number of
                    # parameters would by chance (null mean + 3 sd); otherwise the fixed fold stands
                    if dcost > penalty:
                        trk, path = fitted, "tracked"
                        a = np.zeros(K, complex)
                        a[kk] = a_t / Wk                        # back to strain
                        snr2 = np.abs(a) ** 2 / noise           # against the fold's local noise (mean |G|^2 = 1)
                        # leakage guard in the tracked frame (a wandering tooth decoheres on the fixed fold)
                        peak = np.zeros(K, bool)
                        peak[kk] = fitted["peak"]
                        keep = ok & (snr2 > floor) & peak
                    else:
                        path = "rejected"
            shrink = 1 - 1 / snr2[keep]               # positive-part James-Stein weight
            k = np.nonzero(keep)[0]
            state.combs.append(CombFit(name, sp, off, k, a[keep] * shrink, snr2[keep], is_present, n_ok, n_sig,
                                       n_null, stack_z, thr, trk, path, dcost, penalty, float(lo), float(hi)))
            taken = np.sort(np.r_[taken, f[keep]])
        return state

    def template(self, state: CombState, segment: Segment) -> np.ndarray:
        """Each comb is a periodic waveform g(t/P) times exp(2 pi i offset t): tabulated once on an oversampled
        phase grid (inverse FFT) and interpolated linearly, so the cost is O(n) per comb, not O(n * teeth).
        A tracked comb is G(t) g((t - tau(t))/P) exp(2 pi i offset (t - tau(t)))."""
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
                Gt = None
                if c.track is not None:
                    tau, Gt = _track.evaluate(c.track, tt)
                    tt = tt - tau
                q = np.mod(tt / P, 1.0) * L
                j = np.minimum(q.astype(np.int64), L - 1)
                r = q - j
                v = g[j] * (1 - r) + g[j + 1] * r
                if c.offset:
                    v = v * np.exp(2j * np.pi * c.offset * tt)
                if Gt is not None:
                    v = v * Gt
                out[s:s + chunk] += np.real(v)
        return out


COMPONENT = CombComponent
