"""A PE sample's detector strain on a segment, reproducing bilby 1.0.4 / bilby_pipe 1.0.2 (GWTC-2.1's generator).

- spins: SimInspiralTransformPrecessingNewInitialConditions(theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2,
  m1, m2, f_ref, phase) -> iota, spin vectors (bilby's bilby_to_lalsimulation_spins);
- SimInspiralChooseFDWaveform(..., distance, iota, phase, 0, 0, 0, df, f_min, f_max, f_ref, laldict, approximant);
- detector: (F+ h+ + Fx hx) exp(-2 pi i f (t_geo + delay - t_start)), antenna pattern and delay at geocent_time;
- calibration: cubic interpolation in log10 f over the sample's 10 spline nodes, 0 outside; the factor
  (1 + dA)(2 + i dphi)/(2 - i dphi).
Validation (docs/research/2026-12-24-lvktemplate.md): iota and the stored optimal SNRs are reproduced (up to bilby's
Tukey factor); with the legacy settings GW190521 matches within 0.1 % (today's defaults: 3 % off)."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import numpy as np

#: GWTC-2.1 ran lalsimulation 2.4.0; today's defaults differ (PrecVersion 300, HM 122022, FinalSpinMod 4)
LEGACY = {"prec": 223, "hm": 122019, "fsm": 3}


_SHORT = {"prec": "PhenomXPrecVersion", "hm": "PhenomXHMReleaseVersion", "fsm": "PhenomXPFinalSpinMod"}


def _laldict(settings):
    """LAL dict of waveform flags: ``settings`` maps a flag to its value, either by the short names of LEGACY
    (prec, hm, fsm) or by the LAL name as a PE file's ``approximant_flags`` stores it (e.g. PhenomXPrecVersion),
    inserted with SimInspiralWaveformParamsInsert<name>."""
    import lal
    import lalsimulation as ls
    d = lal.CreateDict()
    for k, v in (settings or {}).items():
        getattr(ls, f"SimInspiralWaveformParamsInsert{_SHORT.get(k, k)}")(d, int(v))
    return d


def polarisations(p, f_ref, df, f_min, f_max, settings=LEGACY, approximant="IMRPhenomXPHM"):
    """hp, hc (complex, on 0..f_max in steps df) and iota for one sample (structured-array row)."""
    import lal
    import lalsimulation as ls
    m1, m2 = p["mass_1"] * lal.MSUN_SI, p["mass_2"] * lal.MSUN_SI
    iota, s1x, s1y, s1z, s2x, s2y, s2z = ls.SimInspiralTransformPrecessingNewInitialConditions(
        float(p["theta_jn"]), float(p["phi_jl"]), float(p["tilt_1"]), float(p["tilt_2"]), float(p["phi_12"]),
        float(p["a_1"]), float(p["a_2"]), m1, m2, f_ref, float(p["phase"]))
    hp, hc = ls.SimInspiralChooseFDWaveform(m1, m2, s1x, s1y, s1z, s2x, s2y, s2z,
                                            float(p["luminosity_distance"]) * 1e6 * lal.PC_SI, iota,
                                            float(p["phase"]), 0.0, 0.0, 0.0, df, f_min, f_max, f_ref,
                                            _laldict(settings), ls.GetApproximantFromString(approximant))
    n = int(round(f_max / df)) + 1
    return hp.data.data[:n].copy(), hc.data.data[:n].copy(), iota


def regrid(h, df_gen, df, fs, post=2.0):
    """``h`` (lal FD convention, on 0..fs/2 in steps ``df_gen``, merger near t = 0) on the finer grid ``df``: its
    time series over the 1/df_gen-periodic window [-(1/df_gen - post), post) s about t = 0 (the window of a bilby
    analysis of duration 1/df_gen with ``post`` s after the trigger), zero-padded to 1/df s. Values at the common
    frequencies are unchanged."""
    n_gen, n = int(round(fs / df_gen)), int(round(fs / df))
    if n < n_gen:
        raise ValueError(f"regrid: target 1/df = {1 / df} s is shorter than the generation's {1 / df_gen} s")
    x = np.fft.irfft(h[: n_gen // 2 + 1], n_gen)
    k = int(round(post * fs))
    y = np.zeros(n)
    y[:k] = x[:k]
    y[n - (n_gen - k):] = x[k:]
    return np.fft.rfft(y)


def calibration(p, ifo, f):
    """The sample's calibration factor for ``ifo`` at frequencies ``f`` (1 where the sample has no spline)."""
    from scipy.interpolate import interp1d
    if f"recalib_{ifo}_frequency_0" not in p.dtype.names:
        return np.ones_like(f, dtype=complex)
    k = sum(1 for n in p.dtype.names if n.startswith(f"recalib_{ifo}_frequency_"))
    nodes = np.log10([p[f"recalib_{ifo}_frequency_{i}"] for i in range(k)])
    a = interp1d(nodes, [p[f"recalib_{ifo}_amplitude_{i}"] for i in range(k)], kind="cubic", bounds_error=False,
                 fill_value=0.0)
    ph = interp1d(nodes, [p[f"recalib_{ifo}_phase_{i}"] for i in range(k)], kind="cubic", bounds_error=False,
                  fill_value=0.0)
    lf = np.log10(np.maximum(f, 1e-3))
    da, dp = a(lf), ph(lf)
    return (1 + da) * (2 + 1j * dp) / (2 - 1j * dp)


def detector_fd(p, ifo, f, hp, hc, t_start, calibrate=True):
    from pycbc.detector import Detector
    det = Detector(ifo)
    t = float(p["geocent_time"])
    fp, fc = det.antenna_pattern(float(p["ra"]), float(p["dec"]), float(p["psi"]), t)
    dt = t + det.time_delay_from_earth_center(float(p["ra"]), float(p["dec"]), t) - t_start
    h = (fp * hp + fc * hc) * np.exp(-2j * np.pi * f * dt)
    if calibrate:
        h = h * calibration(p, ifo, f)
    return h


def strain_on_segment(p, f_ref, seg, protected, f_min=15.0, taper=(15.0, 18.0), edge=0.25, calibrate=True,
                      settings=LEGACY, approximant="IMRPhenomXPHM", resolution=None):
    """Detector strain of sample ``p`` on the segment grid of ``seg`` (``seg.ifo``): generated on a power-of-two
    chunk that holds the protected window (GPS ``protected`` = (start, end)) with >= 8 s on each side, the
    frequency series tapered in ``taper`` (sin^2), the time series tapered over ``edge`` s at the protected
    window's edges and zero outside it. ``resolution`` (duration, post-trigger duration) in s: generate on the PE
    analysis' own grid df = 1/duration and :func:`regrid` it (the chunk is then >= duration long); None: generate on
    the chunk's grid. Why: IMRPhenomXPHM-SpinTaylor (PrecVersion 320) starts its backward spin integration at a
    frequency set by df, and some samples depend on it strongly (GW230904_051013: overlap 0.83, 1.2 rad between
    df = 1/32 and 1/64 Hz). Returns (array of length seg.n, fraction of the chunk's energy outside the tapered
    window)."""
    a, b = protected
    fs = seg.fs
    T = 2.0 ** np.ceil(np.log2(max(64.0, b - a + 16.0, resolution[0] if resolution else 0.0)))
    t_geo = float(p["geocent_time"])
    before = max(48.0, t_geo - a + 8.0)
    if before > T - (b - t_geo) - 8.0:
        T *= 2
    n = int(T * fs)
    i0 = int(round((t_geo - before - seg.t0) * fs))
    t_start = seg.t0 + i0 / fs
    df = 1.0 / T
    if resolution:
        df_gen = 1.0 / resolution[0]
        hp, hc, _ = polarisations(p, f_ref, df_gen, f_min, fs / 2, settings, approximant)
        hp, hc = (regrid(x, df_gen, df, fs, resolution[1]) for x in (hp, hc))
    else:
        hp, hc, _ = polarisations(p, f_ref, df, f_min, fs / 2, settings, approximant)
    f = np.arange(len(hp)) * df
    w = np.sin(0.5 * np.pi * np.clip((f - taper[0]) / (taper[1] - taper[0]), 0, 1)) ** 2
    h = detector_fd(p, seg.ifo, f, hp * w, hc * w, t_start, calibrate)
    x = np.fft.irfft(h, n) * fs          # lal FD convention h(f) = dt * sum, so x = fs * irfft
    t = t_start + np.arange(n) / fs
    tw = np.sin(0.5 * np.pi * np.clip(np.minimum(t - a, b - t) / edge, 0, 1)) ** 2
    lost = float(np.sum((x * (1 - tw)) ** 2) / max(np.sum(x ** 2), 1e-300))
    out = np.zeros(seg.n)
    lo, hi = max(0, i0), min(seg.n, i0 + n)
    if hi > lo:
        out[lo:hi] = (x * tw)[lo - i0:hi - i0]
    return out, lost
