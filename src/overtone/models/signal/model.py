"""The gravitational-wave signal: one compact-binary waveform fitted jointly across detectors."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import itertools
from dataclasses import dataclass

import numpy as np
from pycbc.filter import highpass, matched_filter, sigma
from pycbc.psd import interpolate, inverse_spectrum_truncation
from pycbc.types import FrequencySeries, TimeSeries
from pycbc.waveform import get_td_waveform
from scipy.ndimage import maximum_filter1d, median_filter

from overtone.core.component import Component, Footprint
from overtone.core.segment import Event, Segment

HIGHPASS = 15.0     # Hz, applied before PSD estimation and matched filtering
EDGE = 2.0          # s cropped from each end after the high-pass (filter transients)
SNR_EDGE = 4.0      # s cropped from each end of the SNR series (template wrap-around)
PSD_GAP = 16.0      # s between the end of the PSD data and the start of the protected window
MIN_PSD = 16.0      # s; less data than this for the PSD span triggers the fallback
FLOOR_HZ = 4.0      # Hz, running-median width of the PSD floor
PSD_FLOOR = 0.8     # the PSD is floored at this fraction of its running median (3 sigma of a 512 s, 4 s Welch bin)


@dataclass
class SignalState:
    m1: float
    m2: float
    snr: complex            # complex matched-filter peak
    t_peak: float           # s from segment t0
    waveform: np.ndarray    # aligned, scaled time-domain waveform
    w_start: float          # s from segment t0
    psd: FrequencySeries    # estimated once per run
    chi: float = 0.0        # aligned spin, chi1z = chi2z = chi (so chi_eff = chi); 0 in runs before v1.3


def _series(seg: Segment, start: float, end: float) -> TimeSeries:
    """pycbc TimeSeries of ``seg`` between GPS ``start`` and ``end`` (clipped to the segment)."""
    i0 = max(0, int(np.ceil((start - seg.t0) * seg.fs)))
    i1 = max(i0, min(seg.n, int(np.floor((end - seg.t0) * seg.fs))))
    return TimeSeries(np.asarray(seg.data[i0:i1], dtype=np.float64), delta_t=1 / seg.fs,
                      epoch=seg.t0 + i0 / seg.fs)


def _condition(ts: TimeSeries) -> TimeSeries:
    return highpass(ts, HIGHPASS).crop(EDGE, EDGE)


def _floored(psd: FrequencySeries) -> FrequencySeries:
    """max(psd, PSD_FLOOR x running median over FLOOR_HZ): no bin below the smooth floor (notches from over-subtracted
    lines). A median-Welch bin of 512 s in 4 s segments scatters by ~7 %, so 0.8 only catches real notches."""
    p = np.asarray(psd)
    floor = median_filter(p, size=int(FLOOR_HZ / psd.delta_f) | 1, mode="nearest")
    return FrequencySeries(np.maximum(p, PSD_FLOOR * floor), delta_f=psd.delta_f, epoch=psd.start_time)


AUTO_MC = (4.0, 150.0, 1.04)                 # detector-frame chirp mass: geometric grid (start, stop, factor)
AUTO_Q = (1.0, 0.8, 0.6, 0.45, 0.3, 0.2)      # coarse mass ratios m2/m1
AUTO_FINE = (0.03, 0.005, 0.05)               # fine stage: +-3 % in chirp mass in 0.5 % steps; q in 0.05 steps
# spin stage (v1.3), at each chi of spin_grid: chirp mass +-8 % of the chi = 0 coarse best in 2 % steps x these q
SPIN_MC = (0.08, 0.02)
SPIN_Q = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.2, 0.12)
# refinement around the best (Mc, q, chi): +-2 % in 0.5 % steps, q +-0.1 in 0.05, chi +-0.06 in 0.03
SPIN_FINE = ((0.02, 0.005), (0.10, 0.05), (0.06, 0.03))
Q_MIN, CHI_MAX = 0.08, 0.95                    # validity box kept by the refinement (IMRPhenomD: q >= 1/18, |chi| < 1)


def inband_duration(mc_det: float, f_low: float = 15.0) -> float:
    """Newtonian time to merger [s] from frequency ``f_low`` [Hz] for detector-frame chirp mass ``mc_det`` [Msun]:
    tau = 5/256 (pi f)^(-8/3) (G Mc / c^3)^(-5/3)."""
    tm = 4.925490947e-6 * mc_det                 # G Msun / c^3 [s] x Mc
    return float(5.0 / 256.0 * (np.pi * f_low) ** (-8.0 / 3.0) * tm ** (-5.0 / 3.0))


def protect_window(mc_det: float | None, f_low: float = 15.0, margin: float = 1.1, pad: float = 0.5,
                   minimum: float = 4.0, after: float = 1.0) -> tuple[float, float]:
    """The protected window (s around the merger) for a binary of detector-frame chirp mass ``mc_det``: from
    ``margin`` x its in-band duration from ``f_low`` (15 Hz: the lowest frequency any noise model fits, the signal's
    high-pass) plus ``pad`` s, at least ``minimum`` s, to ``after`` s past the merger (ringdown). ``mc_det`` None
    (no catalogue value): the lightest chirp mass of the auto search, AUTO_MC[0] (a conservative ~52 s).
    Decided before any fit, from the catalogue, so no noise fit depends on the window's data."""
    mc = AUTO_MC[0] if mc_det is None else mc_det
    return (-max(minimum, margin * inband_duration(mc, f_low) + pad), after)


def chirp_mass(m1: float, m2: float) -> float:
    return float((m1 * m2) ** 0.6 / (m1 + m2) ** 0.2)


def _masses(mc: float, q: float) -> tuple[float, float]:
    """(m1, m2) from chirp mass and mass ratio q = m2/m1 <= 1."""
    m1 = mc * (1 + q) ** 0.2 / q ** 0.6
    return float(m1), float(q * m1)


def _protected_start(seg: Segment, gps: float) -> float:
    starts = [m.start for m in seg.masks if m.purpose == "protected"]
    return min(starts) if starts else gps


def _unprotected_runs(seg: Segment) -> list[TimeSeries]:
    """The contiguous unprotected stretches of ``seg``."""
    ok = np.concatenate(([False], seg.fit_mask(), [False]))
    runs = np.flatnonzero(np.diff(ok.astype(np.int8))).reshape(-1, 2)   # [start, end) sample indices
    return [_series(seg, seg.t0 + i0 / seg.fs, seg.t0 + i1 / seg.fs) for i0, i1 in runs]


def _sliding_max(x: np.ndarray, half: int) -> np.ndarray:
    return maximum_filter1d(x, size=2 * half + 1, mode="constant", cval=0.0)


class SignalComponent(Component):
    name = "signal"
    version = "1.3.1"
    kind = "signal"

    @classmethod
    def default_settings(cls) -> dict:
        return {
            "approximant": "IMRPhenomD",
            "f_lower": 20.0,                            # Hz
            "window": (-32.0, 32.0),                    # s around event.gps
            "psd_span": 512.0,                          # s
            # "auto" (default, v1.2): a two-stage search in detector-frame chirp mass and mass ratio (AUTO_MC,
            # AUTO_Q), then a fine grid around the best (any stellar-mass binary); or (start, stop, step) for m1 and
            # m2, Msun, e.g. ((30, 46, 1.0), (24, 42, 1.0)), the GW150914 prior of v1.1
            "mass_grid": "auto",
            "max_delay": 0.010,                         # s, largest inter-detector arrival-time difference
            # v1.3: equal aligned spins chi1z = chi2z = chi searched over (start, stop, step), refined around the
            # best point; None: non-spinning (v1.2). The approximant must take aligned spins (IMRPhenomD,
            # IMRPhenomXAS, SEOBNRv4_opt, ...).
            "spin_grid": (-0.3, 0.6, 0.1),
        }

    def __init__(self, settings: dict | None = None):
        super().__init__(settings)
        self._fitted: dict[str, tuple[float, float]] = {}   # ifo -> (fs, fit window in s from t0)

    def footprint(self, ifo: str) -> Footprint:
        """Band (f_lower, fs/2) over the fit window; both depend on the event, so known after fit_event."""
        if ifo not in self._fitted:
            raise RuntimeError(f"signal: footprint for {ifo!r} is known only after fit_event")
        fs, times = self._fitted[ifo]
        return Footprint(bands=((self.settings["f_lower"], fs / 2),), times=(times,))

    def fit(self, segment: Segment, previous=None):
        raise NotImplementedError("signal is fitted per event")

    # --- pieces -------------------------------------------------------------------------------------------

    def _psd(self, seg: Segment, gps: float, delta_f: float, length: int) -> FrequencySeries:
        """One-off PSD (notebook 2's ``prepare``) from ``psd_span`` s ending PSD_GAP s before the protected
        window.

        Fallback: if the segment holds less than MIN_PSD s of that span (short synthetic segments), use the
        segment's data outside the protected window instead: the duration-weighted mean of the PSDs of each
        unprotected stretch of at least MIN_PSD s. Using all of it, not just the longest stretch, matters:
        with few Welch averages 1/PSD is biased high, which inflates the matched-filter SNR.

        Each Welch PSD is floored at PSD_FLOOR x its running median over FLOOR_HZ (`_floored`): a noise model that
        over-subtracts (a notch below the floor in a line core) must not make the matched filter trust those
        bins more than the noise floor."""
        end = _protected_start(seg, gps) - PSD_GAP
        pieces = [_series(seg, end - self.settings["psd_span"], end)] if end - seg.t0 >= MIN_PSD else []
        if not pieces or pieces[0].duration < MIN_PSD:           # v1.3.1: also when the span starts after `end`
            pieces = [ts for ts in _unprotected_runs(seg) if ts.duration >= MIN_PSD]
            if not pieces:
                raise ValueError(f"signal: {seg.ifo} has no {MIN_PSD:g} s of unprotected data for the PSD")
        weights = np.array([ts.duration for ts in pieces])
        psds = [interpolate(_floored(_condition(ts).psd(4)), delta_f, length=length) for ts in pieces]
        psd = sum(w * p for w, p in zip(weights / weights.sum(), psds))
        return inverse_spectrum_truncation(psd, int(4 * seg.fs), low_frequency_cutoff=HIGHPASS)

    def _template(self, m1: float, m2: float, s: TimeSeries, chi: float = 0.0) -> TimeSeries:
        spin = {"spin1z": chi, "spin2z": chi} if chi else {}
        hp, _ = get_td_waveform(approximant=self.settings["approximant"], mass1=m1, mass2=m2,
                                delta_t=s.delta_t, f_lower=self.settings["f_lower"], **spin)
        if len(hp) > len(s):            # v1.3.1: keep the last len(s) samples (the merger end), 1 s sin^2 taper
            m = min(int(1.0 / s.delta_t), len(s) // 4)
            x = hp.numpy()[-len(s):].copy()
            x[:m] *= np.sin(0.5 * np.pi * (np.arange(m) + 0.5) / m) ** 2
            hp = TimeSeries(x, delta_t=hp.delta_t, epoch=float(hp.start_time) + (len(hp) - len(s)) * hp.delta_t)
        hp.resize(len(s))
        return hp.cyclic_time_shift(hp.start_time)      # merger at t=0, wrapped

    def _snr(self, m1, m2, data, psds, chi: float = 0.0):
        """Per-detector complex SNR series (cropped) and the unit-template they were filtered with. The template
        is generated once and shared by the detectors whose data have the same length and rate."""
        out, cache = {}, {}
        for ifo, s in data.items():
            key = (len(s), float(s.delta_t))
            if key not in cache:
                tpl = self._template(m1, m2, s, chi)
                cache[key] = (tpl, tpl.to_frequencyseries())
            tpl, htilde = cache[key]
            z = matched_filter(htilde, s, psd=psds[ifo], low_frequency_cutoff=self.settings["f_lower"])
            out[ifo] = (z.crop(SNR_EDGE, SNR_EDGE), tpl)
        return out

    def _joint_peak(self, snrs: dict) -> tuple[float, dict[str, int]]:
        """Maximise sum |z_i(t_i)|^2 with |t_i - t_ref| <= max_delay (ref = first detector).
        Returns the network SNR^2 and each detector's peak index into its own SNR series."""
        ifos = list(snrs)
        ref = snrs[ifos[0]]
        dt = float(ref.delta_t)
        half = int(np.floor(self.settings["max_delay"] / dt + 1e-9))
        total = np.abs(ref.numpy()) ** 2
        on_ref = {}
        for ifo in ifos[1:]:
            z = snrs[ifo]
            if not np.isclose(float(z.delta_t), dt):
                raise ValueError(f"signal: {ifo} sample rate differs from {ifos[0]}")
            off = int(round((float(z.start_time) - float(ref.start_time)) / dt))
            p = np.zeros(len(ref))                      # |z|^2 on the reference grid
            src = np.abs(z.numpy()) ** 2
            lo, hi = max(0, off), min(len(ref), off + len(src))
            p[lo:hi] = src[lo - off:hi - off]
            on_ref[ifo] = (p, off)
            total = total + _sliding_max(p, half)
        k = int(np.argmax(total))
        peaks = {ifos[0]: k}
        for ifo, (p, off) in on_ref.items():
            lo = max(0, k - half)
            j = lo + int(np.argmax(p[lo:k + half + 1])) - off
            if not 0 <= j < len(snrs[ifo]):
                raise ValueError(f"signal: the joint peak falls outside the {ifo} SNR series "
                                 f"(its start differs from {ifos[0]} by {off * dt:.3f} s)")
            peaks[ifo] = j
        return float(total[k]), peaks

    def _spins(self) -> list[float]:
        g = self.settings.get("spin_grid")
        if g is None:
            return [0.0]
        a, b, d = g
        return [round(float(c), 6) for c in np.arange(a, b + d / 2, d)]

    def _stat_of(self, points, data, psds) -> dict:
        """Network statistic of each (m1, m2, chi); points where the waveform is undefined are skipped."""
        out = {}
        for p in points:
            if p in out:
                continue
            try:
                out[p] = self._joint_peak({i: z for i, (z, _) in self._snr(p[0], p[1], data, psds, p[2]).items()})[0]
            except (RuntimeError, ValueError):          # waveform not defined there (e.g. too heavy for f_lower)
                continue
        return out

    def _search(self, data, psds) -> tuple[float, float, float]:
        """Best (m1, m2, chi) by the network statistic (see ``mass_grid`` and ``spin_grid``).

        auto: (1) coarse chirp mass x mass ratio at chi = 0 (AUTO_MC x AUTO_Q); (2) without spins (spin_grid None),
        the v1.2 fine stage (AUTO_FINE); with spins, every chi of spin_grid x chirp mass +-SPIN_MC about the coarse
        best x SPIN_Q (mass ratio and spin are degenerate, so q is searched again at every chi), then a refinement
        about the best point (SPIN_FINE). Explicit mass grid: the grid x spin_grid, then chi refined at the best
        masses."""
        spins = self._spins()

        def best_of(stat):
            if not stat:
                raise ValueError("signal: no template of the search grid could be generated")
            return max(stat, key=stat.get)

        if self.settings["mass_grid"] != "auto":
            stat = self._stat_of([(m1, m2, c) for m1, m2 in self._grid() for c in spins], data, psds)
            m1, m2, c0 = best_of(stat)
            if len(spins) > 1:
                (dc, sc) = SPIN_FINE[2]
                stat.update(self._stat_of([(m1, m2, round(float(c), 6)) for c in np.arange(c0 - dc, c0 + dc + sc / 2, sc)
                                           if abs(c) <= CHI_MAX], data, psds))
            return best_of(stat)
        a, b, r = AUTO_MC
        mcs = a * r ** np.arange(int(np.log(b / a) / np.log(r)) + 1)
        coarse = {_masses(mc, q) + (0.0,): mc for mc in mcs for q in AUTO_Q}
        stat = self._stat_of(list(coarse), data, psds)
        mc0 = coarse[best_of(stat)]
        if spins == [0.0]:
            half, step, dq = AUTO_FINE
            fine = [_masses(mc0 * (1 + e), q) + (0.0,) for e in np.arange(-half, half + step / 2, step)
                    for q in np.arange(1.0, 0.149, -dq)]
            stat.update(self._stat_of(fine, data, psds))
            return best_of(stat)
        hm, sm = SPIN_MC
        mid = {_masses(mc0 * (1 + e), q) + (c,): (mc0 * (1 + e), q, c)
               for e in np.arange(-hm, hm + sm / 2, sm) for q in SPIN_Q for c in spins}
        stat.update(self._stat_of(list(mid), data, psds))
        params = dict(mid)
        best = best_of({k: v for k, v in stat.items() if k in params})
        mc1, q1, c1 = params[best]
        (hm, sm), (hq, sq), (hc, sc) = SPIN_FINE
        fine = {}
        for e in np.arange(-hm, hm + sm / 2, sm):
            for q in np.arange(q1 - hq, q1 + hq + sq / 2, sq):
                for c in np.arange(c1 - hc, c1 + hc + sc / 2, sc):
                    if Q_MIN <= q <= 1.0 + 1e-9 and abs(c) <= CHI_MAX:
                        fine[_masses(mc1 * (1 + e), min(float(q), 1.0)) + (round(float(c), 6),)] = None
        stat.update(self._stat_of(list(fine), data, psds))
        return best_of(stat)

    def _grid(self):
        (a0, a1, da), (b0, b1, db) = self.settings["mass_grid"]
        return [(float(m1), float(m2)) for m1, m2 in itertools.product(np.arange(a0, a1, da),
                                                                       np.arange(b0, b1, db)) if m2 <= m1]

    # --- the fit ------------------------------------------------------------------------------------------

    def fit_event(self, event: Event, previous: dict | None = None) -> dict[str, SignalState]:
        w0, w1 = self.settings["window"]
        f_lower = self.settings["f_lower"]
        data = {ifo: _condition(_series(seg, event.gps + w0, event.gps + w1))
                for ifo, seg in event.segments.items()}
        if previous:
            psds = {ifo: previous[ifo].psd for ifo in data}
            first = next(iter(previous.values()))
            m1, m2, chi = first.m1, first.m2, getattr(first, "chi", 0.0)    # fixed for the run
        else:
            psds = {ifo: self._psd(seg, event.gps, data[ifo].delta_f, len(data[ifo]) // 2 + 1)
                    for ifo, seg in event.segments.items()}
            m1, m2, chi = self._search(data, psds)

        snrs = self._snr(m1, m2, data, psds, chi)
        _, peaks = self._joint_peak({ifo: z for ifo, (z, _) in snrs.items()})
        states = {}
        for ifo, seg in event.segments.items():
            z, tpl = snrs[ifo]
            s = data[ifo]
            k = peaks[ifo]
            peak, t_peak = complex(z[k]), float(z.sample_times[k])
            # as notebook 2: unit-sigma template at the peak time, times the complex SNR
            aligned = tpl.cyclic_time_shift(t_peak - float(s.start_time))
            aligned /= sigma(aligned, psd=psds[ifo], low_frequency_cutoff=f_lower)
            aligned = (aligned.to_frequencyseries() * peak).to_timeseries()
            w_start = float(s.start_time) - seg.t0
            states[ifo] = SignalState(m1=m1, m2=m2, snr=peak, t_peak=t_peak - seg.t0,
                                      waveform=np.asarray(aligned.numpy(), dtype=np.float64),
                                      w_start=w_start, psd=psds[ifo], chi=float(chi))
            window = (max(0.0, event.gps + w0 - seg.t0), min(seg.duration, event.gps + w1 - seg.t0))
            self._fitted[ifo] = (seg.fs, window)
        return states

    def template(self, state: SignalState, segment: Segment) -> np.ndarray:
        out = np.zeros(segment.n)
        i0 = int(round(state.w_start * segment.fs))
        lo, hi = max(0, i0), min(segment.n, i0 + len(state.waveform))
        if hi > lo:
            out[lo:hi] = state.waveform[lo - i0:hi - i0]
        return out


COMPONENT = SignalComponent
