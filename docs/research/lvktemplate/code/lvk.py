"""LVK (GWTC-2.1, IMRPhenomXPHM) posterior samples -> detector-frame strain on our segment grid (bilby conventions).

Conventions reproduced from bilby 1.0.4 / bilby_pipe 1.0.2 (the release's generator):
- spins: SimInspiralTransformPrecessingNewInitialConditions(theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2,
  m1, m2, f_ref, phase) -> iota, spin vectors (bilby_to_lalsimulation_spins);
- SimInspiralChooseFDWaveform(..., distance, iota, phase, 0, 0, 0, df, f_min, f_max, f_ref, laldict, XPHM);
- detector: (F+ h+ + Fx hx) exp(-2 pi i f (t_geo + delay - t_start)), antenna/delay at geocent_time;
- calibration (optional): cubic interp1d in log10 f over the sample's nodes, 0 outside,
  factor (1 + dA)(2 + i dphi)/(2 - i dphi).
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import glob

import h5py
import lal
import lalsimulation as ls
import numpy as np
from pycbc.detector import Detector
from scipy.interpolate import interp1d

DL = "/private/tmp/claude-501/s/888114121113/scratchpad/lvktemplate/dl"
LABEL = "C01:IMRPhenomXPHM"
FILES = {"GW150914": "GW150914_095045", "GW151226": "GW151226_033853", "GW170104": "GW170104_101158",
         "GW170814": "GW170814_103043", "GW190521": "GW190521_030229"}
# GWTC-2.1 ran lalsimulation 2.4.0; today's defaults differ (PrecVersion 300, HM 122022, FinalSpinMod 4)
LEGACY = dict(prec=223, hm=122019, fsm=3)


def load(event):
    f = h5py.File(f"{DL}/{FILES[event]}.h5", "r")
    g = f[LABEL]
    s = g["posterior_samples"][()]
    md = g["meta_data/meta_data"]
    meta = {"f_ref": float(md["f_ref"][()][0]), "f_low": float(md["f_low"][()][0]),
            "psds": {k: g["psds"][k][()] for k in g["psds"]}}
    return s, meta


def laldict(settings=None):
    d = lal.CreateDict()
    if settings:
        ls.SimInspiralWaveformParamsInsertPhenomXPrecVersion(d, settings["prec"])
        ls.SimInspiralWaveformParamsInsertPhenomXHMReleaseVersion(d, settings["hm"])
        ls.SimInspiralWaveformParamsInsertPhenomXPFinalSpinMod(d, settings["fsm"])
    return d


def polarisations(p, f_ref, df, f_min, f_max, settings=LEGACY):
    """hp, hc (complex arrays on 0..f_max step df) for one sample (structured-array row)."""
    m1, m2 = p["mass_1"] * lal.MSUN_SI, p["mass_2"] * lal.MSUN_SI
    iota, s1x, s1y, s1z, s2x, s2y, s2z = ls.SimInspiralTransformPrecessingNewInitialConditions(
        float(p["theta_jn"]), float(p["phi_jl"]), float(p["tilt_1"]), float(p["tilt_2"]), float(p["phi_12"]),
        float(p["a_1"]), float(p["a_2"]), m1, m2, f_ref, float(p["phase"]))
    hp, hc = ls.SimInspiralChooseFDWaveform(m1, m2, s1x, s1y, s1z, s2x, s2y, s2z,
                                            float(p["luminosity_distance"]) * 1e6 * lal.PC_SI, iota,
                                            float(p["phase"]), 0.0, 0.0, 0.0, df, f_min, f_max, f_ref,
                                            laldict(settings), ls.IMRPhenomXPHM)
    n = int(round(f_max / df)) + 1
    return hp.data.data[:n].copy(), hc.data.data[:n].copy(), iota


def calib(p, ifo, f):
    nodes = np.log10([p[f"recalib_{ifo}_frequency_{k}"] for k in range(10)])
    a = interp1d(nodes, [p[f"recalib_{ifo}_amplitude_{k}"] for k in range(10)], kind="cubic", bounds_error=False,
                 fill_value=0.0)
    ph = interp1d(nodes, [p[f"recalib_{ifo}_phase_{k}"] for k in range(10)], kind="cubic", bounds_error=False,
                  fill_value=0.0)
    lf = np.log10(np.maximum(f, 1e-3))
    da, dp = a(lf), ph(lf)
    return (1 + da) * (2 + 1j * dp) / (2 - 1j * dp)


def detector_fd(p, ifo, f, hp, hc, t_start, calibrate=True):
    det = Detector(ifo)
    t = float(p["geocent_time"])
    fp, fc = det.antenna_pattern(float(p["ra"]), float(p["dec"]), float(p["psi"]), t)
    dt = t + det.time_delay_from_earth_center(float(p["ra"]), float(p["dec"]), t) - t_start
    h = (fp * hp + fc * hc) * np.exp(-2j * np.pi * f * dt)
    if calibrate:
        h = h * calib(p, ifo, f)
    return h


def strain_on_segment(p, f_ref, seg, gps, prot, T=64.0, before=48.0, f_min=15.0, taper=(15.0, 18.0),
                      calibrate=True, settings=LEGACY):
    """Detector strain of sample p on the full segment grid (zeros outside the protected window, which tapers
    0.25 s at its edges). Returns the array and the fraction of the chunk's energy outside the protected window."""
    fs = seg.fs
    n = int(T * fs)
    i0 = int(round((gps - before - seg.t0) * fs))
    t_start = seg.t0 + i0 / fs
    df = 1.0 / T
    hp, hc, _ = polarisations(p, f_ref, df, f_min, fs / 2, settings)
    f = np.arange(len(hp)) * df
    w = np.clip((f - taper[0]) / (taper[1] - taper[0]), 0, 1)
    w = np.sin(0.5 * np.pi * w) ** 2
    h = detector_fd(p, seg.ifo, f, hp * w, hc * w, t_start, calibrate)
    x = np.fft.irfft(h, n) * fs          # lal FD convention: h(f) = dt * sum, so x = fs * irfft
    t = t_start + np.arange(n) / fs
    a, b = prot
    tw = np.clip(np.minimum(t - a, b - t) / 0.25, 0, 1)
    tw = np.sin(0.5 * np.pi * tw) ** 2
    lost = float(np.sum((x * (1 - tw)) ** 2) / np.sum(x ** 2))
    out = np.zeros(seg.n)
    lo, hi = max(0, i0), min(seg.n, i0 + n)
    out[lo:hi] = (x * tw)[lo - i0:hi - i0]
    return out, lost
