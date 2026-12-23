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


class CalibrationComponent(Component):
    name = "calibration"
    version = "1.1"
    kind = "noise"
    requires_help = ("Put a ResponseComponent() before calibration in the component list, or use "
                     "CalibrationComponent({'gain_aware': False}) (gain_aware=False: no gain modulation).")

    @classmethod
    def default_settings(cls) -> dict:
        return {
            "frequencies": {
                "H1": (35.9, 36.7, 37.3, 331.9, 1083.7),
                "L1": (33.7, 34.7, 35.3, 331.3, 1083.1),
            },
            "search_halfwidth": 0.02,   # Hz
            "band_halfwidth": 1.0,      # Hz
            "gain_aware": True,         # use the response component's g(t) (it must come earlier in the run)
        }

    @property
    def requires(self) -> tuple[str, ...]:
        return ("response",) if self.settings["gain_aware"] else ()

    def _frequencies(self, ifo: str) -> tuple[float, ...]:
        freqs = self.settings["frequencies"]
        if ifo not in freqs:
            raise KeyError(f"calibration: no 'frequencies' setting for detector {ifo!r}")
        return tuple(freqs[ifo])

    def footprint(self, ifo: str) -> Footprint:
        h = self.settings["band_halfwidth"]
        return Footprint(bands=tuple((f - h, f + h) for f in self._frequencies(ifo)))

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
        for f0 in self._frequencies(segment.ifo):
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
            line = CalibrationLine(float(f), complex(sol[0], sol[1]))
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
