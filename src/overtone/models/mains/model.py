"""Power-mains lines (60/120/180 Hz): the witness-free Kalman phase tracker as a smart-filter component."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from overtone.core.component import Component, Footprint
from overtone.core.segment import Segment

from .tracker import MainsTrack, refit_coupling, track_mains
from .witness import bandlimit


class MainsComponent(Component):
    name = "mains"
    version = "1.0"
    kind = "noise"

    @classmethod
    def default_settings(cls) -> dict:
        # per-detector wobble prior (notebook 5, commit 54e547a, 2-component wobble fit); the rest is shared
        return {
            "sigma": {"H1": 5.59e-3, "L1": 11.29e-3},                  # Hz
            "ell": {"H1": 20.04, "L1": 31.98},                         # s
            "slow": {"H1": (15.19e-3, 240.13), "L1": (8.53e-3, 253.39)},   # (Hz, s)
            "band": (50.0, 190.0),
            "bandwidth": 2.0,
            "knot_spacing": 64.0,
            "harmonics": (1, 2, 3),
        }

    def _ifo_settings(self, ifo: str) -> dict:
        out = {}
        for key, value in self.settings.items():
            if key in ("sigma", "ell", "slow"):
                if ifo not in value:
                    raise KeyError(f"mains: no '{key}' setting for detector {ifo!r}")
                value = value[ifo]
            out[key] = value
        return out

    def footprint(self, ifo: str) -> Footprint:
        return Footprint(bands=tuple((60.0 * n - 1.0, 60.0 * n + 1.0) for n in self.settings["harmonics"]))

    def _track(self, data: np.ndarray, fs: float, s: dict, exclude=None, iterations=4) -> MainsTrack:
        x = bandlimit(data, fs, *s["band"])
        return track_mains(x, fs, harmonics=tuple(s["harmonics"]), sigma=s["sigma"], ell=s["ell"],
                           slow=s["slow"], bandwidth=s["bandwidth"], knot_spacing=s["knot_spacing"],
                           iterations=iterations, exclude=exclude)

    def fit(self, segment: Segment, previous=None) -> MainsTrack:
        """Track the mains phase from scratch (``previous`` is ignored); protected samples are excluded."""
        ok = segment.fit_mask()
        # Zero the protected samples before any filtering: the sharp 2 Hz band-pass spreads whatever sits in
        # the protected window over many seconds (1/t tails), so dropping only the decimated samples near it
        # (``exclude``) is not enough to keep a loud transient there out of the fit.
        x = np.where(ok, segment.data, 0.0)
        track = self._track(x, segment.fs, self._ifo_settings(segment.ifo), exclude=~ok)
        # The band-limiting mask is far from flat over 50-190 Hz, so the couplings fitted on the filtered
        # data are not those of the raw strain. Refit them on the raw (zero-filled) data with the phase held
        # fixed, so that the template can be subtracted from the strain itself.
        coeffs = np.array([refit_coupling(track, x, segment.fs, n)[0] for n in track.harmonics])
        return replace(track, coeffs=coeffs)

    def template(self, state: MainsTrack, segment: Segment) -> np.ndarray:
        return state.template(segment.times)

    def calibrate(self, segments: list[Segment], maxiter: int = 200) -> dict:
        """Nelder-Mead on the summed tracker log-likelihood over log(sigma, ell, slow sigma, slow tau),
        started from the current settings. Returns the full settings with this detector's values replaced."""
        ifos = {seg.ifo for seg in segments}
        if len(ifos) != 1:
            raise ValueError(f"mains.calibrate needs segments of a single detector, got {sorted(ifos)}")
        ifo = ifos.pop()
        s0 = self._ifo_settings(ifo)
        # protected samples zero-filled before filtering, as in fit()
        prepared = []
        for seg in segments:
            ok = seg.fit_mask()
            prepared.append((seg, np.where(ok, seg.data, 0.0), ok))

        def unpack(p):
            sg, el, ss, ts = np.exp(p)
            return {**s0, "sigma": sg, "ell": el, "slow": (ss, ts)}

        def cost(p):
            s = unpack(p)
            return -sum(self._track(x, seg.fs, s, exclude=~ok, iterations=2).loglik for seg, x, ok in prepared)

        p0 = np.log([s0["sigma"], s0["ell"], *s0["slow"]])
        res = minimize(cost, p0, method="Nelder-Mead", options={"maxiter": maxiter})
        new = unpack(res.x)
        out = dict(self.settings)
        for key in ("sigma", "ell", "slow"):
            out[key] = {**out[key], ifo: new[key]}
        return out


COMPONENT = MainsComponent
