"""Calibration lines: deliberately driven fixed-frequency, steady-amplitude sinusoids."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from overtone.core.component import Component, Footprint
from overtone.core.segment import Segment
from overtone.dsp import baseband


@dataclass
class CalibrationState:
    lines: list[tuple[float, complex]] = field(default_factory=list)   # (frequency Hz, complex amplitude)


class CalibrationComponent(Component):
    name = "calibration"
    version = "1.0"
    kind = "noise"

    @classmethod
    def default_settings(cls) -> dict:
        return {
            "frequencies": {
                "H1": (35.9, 36.7, 331.9, 1083.7),
                "L1": (34.7, 35.3, 331.3, 1083.1),
            },
            "search_halfwidth": 0.02,   # Hz
            "band_halfwidth": 1.0,      # Hz
        }

    def _frequencies(self, ifo: str) -> tuple[float, ...]:
        freqs = self.settings["frequencies"]
        if ifo not in freqs:
            raise KeyError(f"calibration: no 'frequencies' setting for detector {ifo!r}")
        return tuple(freqs[ifo])

    def footprint(self, ifo: str) -> Footprint:
        h = self.settings["band_halfwidth"]
        return Footprint(bands=tuple((f - h, f + h) for f in self._frequencies(ifo)))

    def fit(self, segment: Segment, previous=None) -> CalibrationState:
        """Fit each line from scratch (``previous`` is ignored), using only unprotected samples."""
        ok = segment.fit_mask()
        t_all = segment.times
        t = t_all[ok]
        h, w = self.settings["search_halfwidth"], self.settings["band_halfwidth"]
        # zero the protected samples first so a loud transient there cannot ring into the usable samples
        data = np.where(ok, segment.data, 0.0)
        edge = 0.05 * segment.duration
        step = max(1, int(segment.fs // (4 * w)))    # complex baseband is +-w wide: 4w Hz output rate suffices
        td, okd = t_all[::step], ok[::step]
        lines = []
        for f0 in self._frequencies(segment.ifo):
            # The band is centred on the nominal f0 and the mask is cos^2 peaking at its centre, so the gain is
            # ~1 within +-0.02 Hz of f0: the amplitude fitted here refers to the raw data.
            z = baseband(data, segment.fs, f0, 2 * w)          # analytic signal of f0 +- w, shifted down by f0
            x = np.real(z * np.exp(2j * np.pi * f0 * t_all))[ok]   # the real band-passed data
            # frequency search on the decimated baseband (the full-rate sum costs ~1000x more, same peak)
            grid = f0 + np.linspace(-h, h, 401)
            zd = z[::step][okd]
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
            k = (t >= edge) & (t <= segment.duration - edge)
            sol, *_ = np.linalg.lstsq(basis[k], x[k], rcond=None)
            lines.append((float(f), complex(sol[0], sol[1])))
        return CalibrationState(lines)

    def template(self, state: CalibrationState, segment: Segment) -> np.ndarray:
        t = segment.times
        out = np.zeros(segment.n)
        for f, a in state.lines:
            out += np.real(a * np.exp(2j * np.pi * f * t))
        return out


COMPONENT = CalibrationComponent
