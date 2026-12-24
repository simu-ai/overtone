"""The gravitational-wave signal taken from a published LVK posterior sample, subtracted as given (not fitted)."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

from dataclasses import dataclass, field, replace

import numpy as np
from pycbc.filter import matched_filter, sigma

from overtone.core.segment import Event, Segment
from overtone.models.signal.model import SignalComponent, SignalState, _condition, _series

from . import pe, waveform


@dataclass
class ExternalSignalState(SignalState):
    """SignalState with the sample's provenance. m1, m2 are the sample's detector-frame masses and chi its chi_eff
    (the leftover check's template family is built about them); snr is the matched-filter SNR of the sample's
    waveform at its own time and phase, <h, d> / |h| (complex, no maximisation); t_peak the peak time of the
    aligned-spin IMRPhenomD (m1, m2, chi) filter on the noise-free waveform (the merger time as the leftover check
    defines it)."""
    sample: int = -1                       # row in the release's posterior_samples
    amplitude: float = 1.0                 # common amplitude refit (all detectors)
    sigma: float = 0.0                     # |h| of the unscaled waveform, PSD as `psd`
    removed: float = 0.0                   # 2 A Re<d,h> - A^2 |h|^2: the residual energy taken away (rho^2 units)
    lost: float = 0.0                      # waveform energy outside the protected window (tapered away)
    provenance: dict = field(default_factory=dict)   # release, file, label, approximant, f_ref, settings, sample


class ExternalSignalComponent(SignalComponent):
    """Kind "signal"; inherits the PSD, matched filter and template machinery of the signal model (v1.3), which the
    leftover check and the comparison with our own search use."""
    name = "external_signal"
    version = "1.0"
    kind = "signal"

    @classmethod
    def default_settings(cls) -> dict:
        return {**SignalComponent.default_settings(),
                "event": None,                  # catalogue name (overtone.data.PE_FILES); None: event.name
                "release": "GWTC-2.1",
                "sample": "maxL",               # "maxL" or a row index of the posterior samples
                "calibrate": True,              # apply the sample's calibration spline
                "amplitude": "common",          # "common": one amplitude refit for all detectors; None: 1
                "f_min": 15.0,                  # Hz, waveform start (tapered over taper)
                "taper": (15.0, 18.0),
                "samples": None}                # tests only: (structured array, meta dict) instead of the release

    def __init__(self, settings: dict | None = None):
        super().__init__(settings)
        self._h: dict = {}                      # (ifo, t0, n, sample) -> (strain, lost)

    def _samples(self, event: Event):
        if self.settings["samples"] is not None:
            s, meta = self.settings["samples"]
            return s, {"release": "injected", "file": None, "label": None, **meta}
        rel = pe.RELEASES[self.settings["release"]]
        return pe.load(self.settings["event"] or event.name, rel)

    def strain(self, p, meta, seg: Segment) -> tuple[np.ndarray, float]:
        """Detector strain of sample row ``p`` on ``seg`` (zero outside the protected window)."""
        rel = pe.RELEASES.get(meta.get("release"))
        settings = rel.waveform if rel else waveform.LEGACY
        prot = [m for m in seg.masks if m.purpose == "protected"]
        if not prot:
            raise ValueError("external_signal: the segment has no protected window")
        window = (min(m.start for m in prot), max(m.end for m in prot))
        return waveform.strain_on_segment(p, meta["f_ref"], seg, window, f_min=self.settings["f_min"],
                                          taper=self.settings["taper"], calibrate=self.settings["calibrate"],
                                          settings=settings, approximant=meta.get("approximant", "IMRPhenomXPHM"))

    def fit_event(self, event: Event, previous: dict | None = None) -> dict[str, ExternalSignalState]:
        w0, w1 = self.settings["window"]
        f_lower = self.settings["f_lower"]
        samples, meta = self._samples(event)
        k, p = pe.pick(samples, self.settings["sample"])
        data = {ifo: _condition(_series(seg, event.gps + w0, event.gps + w1)) for ifo, seg in event.segments.items()}
        if previous:
            psds = {ifo: previous[ifo].psd for ifo in data}
        else:
            psds = {ifo: self._psd(seg, event.gps, data[ifo].delta_f, len(data[ifo]) // 2 + 1)
                    for ifo, seg in event.segments.items()}
        h, hs, lost, z0, sig = {}, {}, {}, {}, {}
        for ifo, seg in event.segments.items():
            key = (ifo, seg.t0, seg.n, k)
            if key not in self._h:
                self._h[key] = self.strain(p, meta, seg)
            h[ifo], lost[ifo] = self._h[key]
            hs[ifo] = _condition(_series(replace(seg, data=h[ifo]), event.gps + w0, event.gps + w1))
            sig[ifo] = float(sigma(hs[ifo], psd=psds[ifo], low_frequency_cutoff=f_lower))
            z0[ifo] = complex(matched_filter(hs[ifo], data[ifo], psd=psds[ifo], low_frequency_cutoff=f_lower)[0])
        if self.settings["amplitude"] == "common":
            amp = sum(z0[i].real * sig[i] for i in h) / sum(sig[i] ** 2 for i in h)
        elif self.settings["amplitude"] is None:
            amp = 1.0
        else:
            raise ValueError(f"external_signal: amplitude {self.settings['amplitude']!r}")
        m1, m2 = float(p["mass_1"]), float(p["mass_2"])
        chi = float(np.clip(p["chi_eff"], -0.95, 0.95)) if "chi_eff" in p.dtype.names else 0.0
        if previous:
            t_peaks = {ifo: previous[ifo].t_peak for ifo in h}
        else:
            snrs = self._snr(m1, m2, hs, psds, chi)
            t_peaks = {ifo: float(z.sample_times[int(np.argmax(np.abs(z.numpy())))]) - event.segments[ifo].t0
                       for ifo, (z, _) in snrs.items()}
        prov = {k_: meta.get(k_) for k_ in ("release", "file", "label", "approximant", "f_ref", "event")}
        prov.update(sample=k, sample_choice=self.settings["sample"], calibrate=self.settings["calibrate"],
                    amplitude=self.settings["amplitude"],
                    log_likelihood=float(p["log_likelihood"]) if "log_likelihood" in p.dtype.names else None)
        states = {}
        for ifo, seg in event.segments.items():
            nz = np.flatnonzero(h[ifo])
            i0, i1 = (int(nz[0]), int(nz[-1]) + 1) if len(nz) else (0, 0)
            states[ifo] = ExternalSignalState(
                m1=m1, m2=m2, snr=z0[ifo], t_peak=t_peaks[ifo], waveform=amp * h[ifo][i0:i1], w_start=i0 / seg.fs,
                psd=psds[ifo], chi=chi, sample=k, amplitude=float(amp), sigma=sig[ifo],
                removed=float(2 * amp * z0[ifo].real * sig[ifo] - amp ** 2 * sig[ifo] ** 2), lost=lost[ifo],
                provenance=prov)
            window = (max(0.0, event.gps + w0 - seg.t0), min(seg.duration, event.gps + w1 - seg.t0))
            self._fitted[ifo] = (seg.fs, window)
        return states


COMPONENT = ExternalSignalComponent
