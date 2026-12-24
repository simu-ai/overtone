"""Calibration lines: deliberately driven fixed-frequency, steady-amplitude sinusoids.

Gain-aware (v1.1): a line that shares the detector-gain wobble g(t) of the ``response`` component (decided per line
by the shared-cause gate) is modelled as Re[A (1 + c g(t)) exp(2 pi i f t)]; the others as Re[A exp(2 pi i f t)]."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt

from overtone.core.component import Component, Footprint
from overtone.core.segment import Segment
from overtone.dsp import baseband
from overtone.modulation import GateResult, coupling_gate

COUPLING_LOWPASS = 0.016    # Hz: couplings are fitted against g low-passed to this (errors-in-variables otherwise)
GATE_GUARD = 8.0            # baseband samples within GATE_GUARD / band_halfwidth s of a protected sample carry the
                            # band filter's ringing from the zero-fill, and are left out of the gate


@dataclass
class CalibrationLine:
    frequency: float
    amplitude: complex
    coupling: complex = 0j                  # c in A (1 + c g(t)); 0 unless the gate passed
    gate: GateResult | None = None          # None when fitted without a response state
    present: bool = True                    # passed the presence gate (absent lines: amplitude 0, not fitted)
    presence_z: float = float("nan")        # the gate's statistic (nan: gate off)
    threshold: float | None = None          # the gate's threshold


@dataclass
class CalibrationState:
    lines: list[CalibrationLine] = field(default_factory=list)
    gain_t: np.ndarray | None = None        # grid of the response state (s from segment start)
    gain_g: np.ndarray | None = None        # g low-passed to COUPLING_LOWPASS on that grid (a copy)


def _lowpass(g, dt, fc):
    """Zero-phase FFT low-pass: flat to fc, cos^2 taper to 0 at 1.5 fc; reflect-padded against wrap-around."""
    n = len(g)
    y = np.concatenate([g[::-1], g, g[::-1]])
    nu = np.fft.rfftfreq(len(y), dt)
    H = np.cos(np.pi / 2 * np.clip((nu - fc) / (0.5 * fc), 0, 1)) ** 2
    return np.fft.irfft(np.fft.rfft(y) * H, len(y))[n:2 * n]


def _gain_at(gain_t, gain_g, t):
    """g interpolated to the times t (cubic), held constant outside its grid."""
    return CubicSpline(gain_t, gain_g)(np.clip(t, gain_t[0], gain_t[-1]))


# Observing runs (GPS start, end) and their calibration-line catalogues per detector (Hz). O1 and O2: the photon
# calibrator and actuator lines, the same frequencies in both runs (checked on GW170104 and GW170814: residues of the
# O1 lines are present at exactly these frequencies in the O2 GWOSC strain, most lines were removed from it). O3: the
# O3 line set as remembered (Pcal 17.1, 410.3 / 434.9, 1083.7 / 1083.1 Hz; actuator lines 15-18 Hz): not verified, the
# presence gate decides (the O3 GWOSC strain has the lines removed: none passes on GW190521).
RUNS = {"O1": (1126051217, 1137254417), "O2": (1164556817, 1187733618), "O3": (1238166018, 1269363618)}
CATALOGUE = {
    "O1": {"H1": (35.9, 36.7, 37.3, 331.9, 1083.7), "L1": (33.7, 34.7, 35.3, 331.3, 1083.1)},
    "O2": {"H1": (35.9, 36.7, 37.3, 331.9, 1083.7), "L1": (33.7, 34.7, 35.3, 331.3, 1083.1)},
    "O3": {"H1": (15.6, 16.4, 17.1, 17.6, 410.3, 1083.7), "L1": (15.1, 15.7, 16.3, 17.1, 17.6, 434.9, 1083.1)},
}


def run_of(gps: float) -> str | None:
    """Observing run containing ``gps`` (None outside O1-O3)."""
    return next((r for r, (a, b) in RUNS.items() if a <= gps <= b), None)


def catalogue(ifo: str, gps: float | None) -> tuple[float, ...]:
    """Candidate calibration lines for ``ifo`` at ``gps``: the run's catalogue, or the union of all runs' catalogues
    if the run is unknown (each candidate is gated for presence, so absent lines cost nothing)."""
    run = None if gps is None else run_of(gps)
    if run is not None:
        return tuple(CATALOGUE[run].get(ifo, ()))
    return tuple(sorted({f for c in CATALOGUE.values() for f in c.get(ifo, ())}))


def presence_z(x, w, fs, freqs, half, seconds=256.0, near=(0.1, 0.6)):
    """Presence statistic of narrow lines: the largest z = P / floor within f +- (half + 2 bins) of each f in a
    Blackman-Harris Welch spectrum of ``seconds`` segments that are fully usable (``w`` >= 1) (the resonance census's
    spectrum, longer segments). The floor is local: the median of P over near[0] < |f - f0| < near[1] Hz, divided by the Gamma(K_eff)
    median bias (a 4 Hz running median is biased low under the steep low-frequency wall, which made noise pass at
    15-18 Hz). Returns (z per line, K_eff, bins searched per line)."""
    from scipy.stats import gamma as gamma_dist
    from overtone.models.resonance.census import ENBW_OVERLAP, _bh_welch
    f, P, K = _bh_welch(x, w, fs, seconds)
    df = f[1] - f[0]
    keff = K / ENBW_OVERLAP
    bias = gamma_dist.median(keff) / keff
    zs, nb = [], 0
    for f0 in freqs:
        j = np.abs(f - f0) <= half + 2 * df
        nb = max(nb, int(j.sum()))
        side = (np.abs(f - f0) > near[0]) & (np.abs(f - f0) < near[1])
        if not j.any() or not side.any():      # above Nyquist
            zs.append(float("nan"))
            continue
        floor = np.median(P[side]) / bias
        zs.append(float(np.max(P[j]) / floor) if floor > 0 else (float("inf") if np.max(P[j]) > 0 else 0.0))
    return np.array(zs), keff, nb


class CalibrationComponent(Component):
    name = "calibration"
    version = "1.2"
    kind = "noise"
    requires_help = ("Put a ResponseComponent() before calibration in the component list, or use "
                     "CalibrationComponent({'gain_aware': False}) (gain_aware=False: no gain modulation).")

    @classmethod
    def default_settings(cls) -> dict:
        return {
            # per detector, or "auto": the catalogue of the observing run containing the segment (CATALOGUE; all
            # runs' lines if the run is unknown)
            "frequencies": {
                "H1": (35.9, 36.7, 37.3, 331.9, 1083.7),
                "L1": (33.7, 34.7, 35.3, 331.3, 1083.1),
            },
            "search_halfwidth": 0.02,   # Hz
            "band_halfwidth": 1.0,      # Hz
            # presence gate (v1.2): a line is fitted only if its census-spectrum z (presence_z) exceeds the
            # Gamma(K_eff) level of false-alarm probability presence_alpha over all candidates' searched bins;
            # None: fit every line (v1.1)
            "presence_alpha": 1e-3,
            "occupied_halfwidth": 0.1,  # Hz around a fitted line, left alone by other components' line searches
            "gain_aware": True,         # use the response component's g(t) (it must come earlier in the run)
        }

    @property
    def requires(self) -> tuple[str, ...]:
        return ("response",) if self.settings["gain_aware"] else ()

    def _frequencies(self, ifo: str, gps: float | None = None) -> tuple[float, ...]:
        freqs = self.settings["frequencies"]
        if freqs == "auto":
            return catalogue(ifo, gps)
        if ifo not in freqs:
            raise KeyError(f"calibration: no 'frequencies' setting for detector {ifo!r}")
        return tuple(freqs[ifo])

    def footprint(self, ifo: str) -> Footprint:
        """+-band_halfwidth around every candidate line (with frequencies "auto": every run's catalogue)."""
        h = self.settings["band_halfwidth"]
        return Footprint(bands=tuple((f - h, f + h) for f in self._frequencies(ifo)))

    def occupied(self, state: CalibrationState, ifo: str) -> tuple[tuple[float, float], ...]:
        """+-occupied_halfwidth around each fitted (present) line."""
        h = self.settings["occupied_halfwidth"]
        return tuple((ln.frequency - h, ln.frequency + h) for ln in state.lines
                     if getattr(ln, "present", True))

    def fit(self, segment: Segment, previous=None, context=None) -> CalibrationState:
        """Fit each line from scratch (``previous`` is ignored), using only unprotected samples. With the response
        state in ``context``, each line is gated for a shared gain wobble and, if it passes, modulated by it."""
        ok = segment.fit_mask()
        t_all = segment.times
        t = t_all[ok]
        h, w = self.settings["search_halfwidth"], self.settings["band_halfwidth"]
        # zero the protected samples first so a loud transient there cannot ring into the usable samples
        data = np.where(ok, segment.data, 0.0)
        edge = 0.05 * segment.duration
        step = max(1, int(segment.fs // (4 * w)))    # complex baseband is +-w wide: 4w Hz output rate suffices
        td, okd = t_all[::step], ok[::step]
        k = (t >= edge) & (t <= segment.duration - edge)

        response = (context or {}).get("response")
        gain_t = gain_g = g_full = None
        if response is not None:
            gain_t = np.array(response.t, dtype=float)
            gain_g = _lowpass(np.asarray(response.g, dtype=float), float(gain_t[1] - gain_t[0]), COUPLING_LOWPASS)
            g_dec = _gain_at(gain_t, gain_g, td)
            # gate samples: unprotected, measured by response, away from the tapered ends and from the zero-fill's ringing
            dist = _distance_to_false(okd, step / segment.fs)
            meas = np.asarray(response.measured, bool)[
                np.clip(np.rint((td - gain_t[0]) / (gain_t[1] - gain_t[0])).astype(int), 0, len(gain_t) - 1)]
            gate_ok = okd & meas & (td >= edge) & (td <= segment.duration - edge) & (dist >= GATE_GUARD / w)

        lines = []
        freqs = self._frequencies(segment.ifo, segment.t0)
        present = np.ones(len(freqs), bool)
        zs = np.full(len(freqs), np.nan)
        thr = None
        if self.settings.get("presence_alpha") and len(freqs):
            from scipy.stats import gamma as gamma_dist
            from overtone.dsp import fade_gaps
            xg, wg = fade_gaps(data, ok, segment.fs, 0.5)
            # 256 s segments (a steady line's z grows with the segment length, a non-stationary floor's does not;
            # at 64 s, O3 noise at 15-18 Hz passed), shorter on short segments (>= 4 segments)
            zs, keff, nb = presence_z(xg, wg, segment.fs, freqs, h, seconds=min(256.0, segment.duration / 4))
            thr = float(gamma_dist.isf(self.settings["presence_alpha"] / (len(freqs) * nb), keff) / keff)
            present = zs > thr                     # nan (above Nyquist) is absent
        for f0, here, z0 in zip(freqs, present, zs):
            if not here:
                lines.append(CalibrationLine(float(f0), 0j, present=False, presence_z=float(z0), threshold=thr))
                continue
            # The band is centred on the nominal f0 and the mask is cos^2 peaking at its centre, so the gain is
            # ~1 within +-0.02 Hz of f0: the amplitude fitted here refers to the raw data.
            z = baseband(data, segment.fs, f0, 2 * w)          # analytic signal of f0 +- w, shifted down by f0
            x = np.real(z * np.exp(2j * np.pi * f0 * t_all))[ok]   # the real band-passed data
            # frequency search on the decimated baseband (the full-rate sum costs ~1000x more, same peak)
            grid = f0 + np.linspace(-h, h, 401)
            zd_all = z[::step]
            zd = zd_all[okd]
            power = np.abs(np.exp(-2j * np.pi * np.outer(grid - f0, td[okd])) @ zd)
            i = int(np.argmax(power))
            f = grid[i]
            if 0 < i < len(grid) - 1:                 # parabolic refinement of the peak
                a, b, c = power[i - 1:i + 2]
                denom = a - 2 * b + c
                if denom < 0:
                    f += 0.5 * (a - c) / denom * (grid[1] - grid[0])
            basis = np.c_[np.cos(2 * np.pi * f * t), -np.sin(2 * np.pi * f * t)]
            # baseband tapers the segment ends (Tukey 0.1, i.e. 5% each side), which would bias the
            # amplitude low: fit the amplitude only on the untapered interior (and unprotected samples).
            sol, *_ = np.linalg.lstsq(basis[k], x[k], rcond=None)
            line = CalibrationLine(float(f), complex(sol[0], sol[1]), presence_z=float(z0), threshold=thr)
            if response is not None:
                # remove the line's offset from f0, so the gate's slow envelope only has to follow its amplitude
                zg = np.where(okd, zd_all, 0.0) * np.exp(-2j * np.pi * (f - f0) * td)
                line.gate = coupling_gate(td, zg, g_dec, gate_ok)
                if line.gate.passed:
                    line.coupling = line.gate.coupling
                    if g_full is None:
                        g_full = _gain_at(gain_t, gain_g, t)
                    # refit A with the modulated basis Re[A (1 + c g) e^{2 pi i f t}]
                    m = (1 + line.coupling * g_full) * np.exp(2j * np.pi * f * t)
                    sol, *_ = np.linalg.lstsq(np.c_[m.real, -m.imag][k], x[k], rcond=None)
                    line.amplitude = complex(sol[0], sol[1])
            lines.append(line)
        return CalibrationState(lines, gain_t, gain_g)

    def template(self, state: CalibrationState, segment: Segment) -> np.ndarray:
        t = segment.times
        out = np.zeros(segment.n)
        g = None
        for ln in state.lines:
            if isinstance(ln, tuple):       # pre-v1.1 states hold (frequency, amplitude) tuples
                ln = CalibrationLine(*ln)
            if not getattr(ln, "present", True):
                continue
            if ln.coupling == 0:
                out += np.real(ln.amplitude * np.exp(2j * np.pi * ln.frequency * t))
            else:
                if g is None:
                    g = _gain_at(state.gain_t, state.gain_g, t)
                out += np.real(ln.amplitude * (1 + ln.coupling * g) * np.exp(2j * np.pi * ln.frequency * t))
        return out


def _distance_to_false(ok, dt):
    """Distance (s) of each sample to the nearest False sample of ``ok`` (inf if there is none)."""
    if ok.all():
        return np.full(len(ok), np.inf)
    return distance_transform_edt(ok) * dt


COMPONENT = CalibrationComponent
