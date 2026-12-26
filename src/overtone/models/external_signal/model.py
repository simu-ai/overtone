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
    waveform at its own time and phase, <h, d> / |h| (complex, no maximisation); t_peak the merger time in the
    signal model's convention (`ExternalSignalComponent.peak_times`: the sample's arrival times plus one common offset
    to the aligned-spin IMRPhenomD filter peak), where the leftover check centres its on-source window."""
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
    version = "1.3"
    kind = "signal"

    @classmethod
    def default_settings(cls) -> dict:
        return {**SignalComponent.default_settings(),
                "event": None,                  # catalogue name (overtone.data.PE_FILES); None: event.name
                "release": "auto",              # a pe.RELEASES name; "auto": pe.release_for(event)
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
        name = self.settings["event"] or event.name
        rel = pe.release_for(name) if self.settings["release"] == "auto" else pe.RELEASES[self.settings["release"]]
        return pe.load(name, rel)

    def strain(self, p, meta, seg: Segment) -> tuple[np.ndarray, float]:
        """Detector strain of sample row ``p`` on ``seg`` (zero outside the protected window)."""
        rel = pe.RELEASES.get(meta.get("release"))
        settings = rel.waveform if rel else waveform.LEGACY
        if settings is None:                    # the release leaves the flags to the file (GWTC-4.0)
            settings = meta.get("flags", {})
        prot = [m for m in seg.masks if m.purpose == "protected"]
        if not prot:
            raise ValueError("external_signal: the segment has no protected window")
        window = (min(m.start for m in prot), max(m.end for m in prot))
        # v1.2: generated from the release's own start frequency when it lies below f_min (the SpinTaylor
        # precession of GWTC-4.0 depends on it: GW230904_051013 changes by 0.68 rad from 13.33 to 15 Hz)
        f_min = min(self.settings["f_min"], meta.get("f_start", np.inf))
        return waveform.strain_on_segment(p, meta["f_ref"], seg, window, f_min=f_min,
                                          taper=self.settings["taper"], calibrate=self.settings["calibrate"],
                                          settings=settings, approximant=meta.get("approximant", "IMRPhenomXPHM"),
                                          resolution=self.resolution(meta, f_min))

    @staticmethod
    def resolution(meta, f_min) -> tuple[float, float] | None:
        """(duration, post-trigger duration) of the PE analysis when the waveform is generated on its grid, else
        None. v1.3: on the analysis' own grid df = 1/duration whenever the file gives the duration and the waveform
        starts no lower than the analysis' own start frequency (f_start, else f_low), so it fits the analysis'
        window as it did in the PE (GWTC-4.0: from 13.33 Hz; the SpinTaylor precession depends on df, see
        waveform.strain_on_segment). GWTC-2.1 / GWTC-3 start at 15 Hz, below their 20 Hz, and keep the chunk's grid
        (their PrecVersion 223 waveforms do not depend on df: overlap 1 - 2e-6)."""
        if "duration" not in meta:
            return None
        if f_min < meta.get("f_start", meta.get("f_low", np.inf)) - 1e-9:
            return None
        return meta["duration"], meta.get("post_trigger", 2.0)

    def peak_times(self, p, event: Event, hs: dict, psds: dict, m1: float, m2: float, chi: float,
                   search: float = 0.02) -> dict[str, float]:
        """Merger time per detector (s from the segment start) in the signal model's convention: the sample's
        arrival times t_i (geocent_time + the detector's delay, so the H1-L1 difference is the sample's sky delay)
        plus one common offset, the delta in +-``search`` s maximising sum_i |z_i(t_i + delta)|^2 of the aligned-spin
        (m1, m2, chi) filter on the noise-free waveforms ``hs``. Per-detector argmax |z| instead can pick a
        neighbouring cycle (GW151226 H1: 6 ms); XPHM's time origin sits ~3.5 ms before the IMRPhenomD peak."""
        from pycbc.detector import Detector
        snrs = self._snr(m1, m2, hs, psds, chi)
        tg, ra, dec = float(p["geocent_time"]), float(p["ra"]), float(p["dec"])
        arrival = {ifo: tg + Detector(ifo).time_delay_from_earth_center(ra, dec, tg) for ifo in hs}
        ref = next(iter(snrs.values()))[0]
        dt = float(ref.delta_t)
        deltas = np.arange(-int(search / dt), int(search / dt) + 1) * dt
        total = np.zeros(len(deltas))
        for ifo, (z, _) in snrs.items():
            a = np.abs(z.numpy()) ** 2
            k = np.round((arrival[ifo] + deltas - float(z.start_time)) / dt).astype(int)
            ok = (k >= 0) & (k < len(a))
            total[ok] += a[k[ok]]
        best = float(deltas[int(np.argmax(total))])
        return {ifo: arrival[ifo] + best - event.segments[ifo].t0 for ifo in hs}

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
            t_peaks = self.peak_times(p, event, hs, psds, m1, m2, chi)
        prov = {k_: meta.get(k_) for k_ in ("release", "file", "label", "approximant", "f_ref", "event", "flags")}
        prov.update(resolution=self.resolution(meta, min(self.settings["f_min"], meta.get("f_start", np.inf))),
                    sample=k, sample_choice=self.settings["sample"], calibrate=self.settings["calibrate"],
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
