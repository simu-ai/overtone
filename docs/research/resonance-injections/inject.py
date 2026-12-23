"""Signal absorption of the resonance component (v1.0), measured with injections on GW150914 data.

Data: the frozen round-1 residual of the hour (`scratchpad/uniform/cache/run_v02.npz`: raw minus response-modulated
calibration, mains v1.2, comb and signal), i.e. what resonance sees as its partial residual. Protected window: merger
-4 / +1 s, as in `overtone.data.load_event`.

1. Sine-Gaussians s(t) = A exp(-((t - t0) / tau)^2) cos(2 pi f (t - t0)), outside the window (t0 = 1200 s and 2400 s),
   at each line's centre, +-FWHM and +-0.1 Hz, tau = 0.5, 2, 8 s, SNR 10 against the local floor. The component is
   refitted with only the line's band (as configured by default, or as the census would make it). Absorbed fraction of
   the signal's amplitude = <T(d + s) - T(d), s> / <s, s> (plain inner product: the band is narrow and the floor flat).
2. A GW150914-like chirp (IMRPhenomD 36+36 Msun, SNR 24 against the median PSD, 15-1000 Hz) with its merger at the
   protected time (window: must be bit-identical), and outside it at merger + 10 s and - 60 s (all default bands of the
   detector). Absorbed fraction of SNR^2 = <dT, h>_w / <h, h>_w (whitened, 15-1000 Hz).
Run:  uv run python docs/research/resonance-injections/inject.py  (about 10 min on 6 cores).
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.signal import welch

from overtone.core import Interval, Segment
from overtone.models.resonance import ResonanceComponent

SNAP = "/private/tmp/claude-501/s/888114121113/scratchpad/uniform/cache/run_v02.npz"
OUT = __file__.rsplit("/", 1)[0] + "/injections.json"
FS, T0, GPS = 4096.0, 1126256896.0, 1126259462.4
TC = GPS - T0
# (ifo, label, band, centre, FWHM) - centres and widths from the fitted v1.0 states on this hour
LINES = [("H1", "40.94 Hz (Lorentzian, FWHM 3.1 mHz)", (40.65, 41.21), 40.9372, 0.00305),
         ("H1", "28.21 Hz (Lorentzian, FWHM 1.7 mHz)", (28.06, 28.36), 28.2134, 0.00171),
         ("L1", "27.90 Hz (Lorentzian, FWHM 1.4 mHz)", (27.73, 28.05), 27.8954, 0.00144),
         ("H1", "1004.54 Hz (violin carrier, census band)", (1004.334, 1004.728), 1004.5368, 0.0)]
TAUS = (0.5, 2.0, 8.0)
T_INJ = (1200.0, 2400.0)


def data(ifo):
    return np.load(SNAP)[f"{ifo}_res"]


def segment(x, ifo):
    return Segment(x, FS, T0, ifo, "GW150914", masks=(Interval(GPS - 4.0, GPS + 1.0),))


def comp_for(ifo, band):
    return ResonanceComponent({"bands": {ifo: ((band[0], band[1], "C"),)}, "census": False})


def sine_gaussian(n, f, tau, t0, amp):
    t = np.arange(n) / FS
    k = np.abs(t - t0) < 6 * tau
    s = np.zeros(n)
    s[k] = amp * np.exp(-((t[k] - t0) / tau) ** 2) * np.cos(2 * np.pi * f * (t[k] - t0))
    return s


def floor_at(x, f):
    fw, P = welch(x, fs=FS, nperseg=int(16 * FS), average="median")
    k = (np.abs(fw - f) > 1.0) & (np.abs(fw - f) < 3.0)
    return float(np.median(P[k]))


def one(job):
    ifo, band, f, tau, t0, base_tpl_path = job
    x = data(ifo)
    n = len(x)
    S = floor_at(x, f)
    # SNR^2 = (2 / S) int s^2 dt for a narrowband signal on a flat one-sided PSD S
    unit = sine_gaussian(n, f, tau, t0, 1.0)
    amp = 10.0 / np.sqrt(2 / S * np.sum(unit ** 2) / FS)
    s = amp * unit
    c = comp_for(ifo, band)
    seg = segment(x + s, ifo)
    tpl = c.template(c.fit(seg), seg)
    d = tpl - np.load(base_tpl_path)
    return float(np.dot(d, s) / np.dot(s, s))


def chirp(n, snr, fP, PP, t_merger):
    from pycbc.waveform import get_td_waveform
    hp, _ = get_td_waveform(approximant="IMRPhenomD", mass1=36, mass2=36, delta_t=1 / FS, f_lower=15.0, distance=1.0)
    h = hp.numpy()
    i_peak = int(np.argmax(np.abs(h)))
    x = np.zeros(n)
    i0 = int(round(t_merger * FS)) - i_peak
    x[i0:i0 + len(h)] = h
    return x * snr / np.sqrt(inner(x, x, fP, PP))


def inner(a, b, fP, PP):
    n = len(a)
    A, B = np.fft.rfft(a) / FS, np.fft.rfft(b) / FS
    f = np.fft.rfftfreq(n, 1 / FS)
    P = np.interp(f, fP, PP)
    k = (f >= 15) & (f <= 1000)
    return 4 * np.real(np.sum(A[k] * np.conj(B[k]) / P[k])) * (f[1] - f[0])


def main():
    out = {"sine_gaussians": [], "chirp": []}
    t_start = time.perf_counter()
    jobs, keys = [], []
    for ifo, label, band, f0, fwhm in LINES:
        x = data(ifo)
        c = comp_for(ifo, band)
        seg = segment(x, ifo)
        st = c.fit(seg)
        p = f"/private/tmp/claude-501/s/888114121113/scratchpad/res/inj_base_{ifo}_{band[0]:.3f}.npy"
        np.save(p, c.template(st, seg))
        b = st.bands[0]
        print(ifo, label, "fit:", np.round(b.fit.nu + b.j0 / 3840, 4), np.round(1e3 * b.fit.gamma, 2), flush=True)
        offs = [("centre", 0.0), ("-0.1 Hz", -0.1), ("+0.1 Hz", 0.1)]
        if fwhm > 0:
            offs[1:1] = [("-FWHM", -fwhm), ("+FWHM", fwhm)]
        for name, df in offs:
            for tau in TAUS:
                for t0 in T_INJ:
                    jobs.append((ifo, band, f0 + df, tau, t0, p))
                    keys.append((ifo, label, name, f0 + df, tau, t0))
    with Pool(6) as pool:
        res = pool.map(one, jobs)
    for k, r in zip(keys, res):
        out["sine_gaussians"].append(dict(ifo=k[0], line=k[1], offset=k[2], f=k[3], tau=k[4], t0=k[5], absorbed=r))
    print("sine-Gaussians done", round(time.perf_counter() - t_start), "s", flush=True)
    # chirp: all default bands of the detector
    for ifo in ("H1", "L1"):
        x = data(ifo)
        n = len(x)
        fP, PP = welch(x, fs=FS, nperseg=int(16 * FS), average="median")
        c = ResonanceComponent({"census": False})
        base = c.template(c.fit(segment(x, ifo)), segment(x, ifo))
        for name, tm in (("in window", TC), ("merger +10 s", TC + 10.0), ("merger -60 s", TC - 60.0)):
            h = chirp(n, 24.0, fP, PP, tm)
            seg = segment(x + h, ifo)
            tpl = c.template(c.fit(seg), seg)
            d = tpl - base
            hh = inner(h, h, fP, PP)
            r = dict(ifo=ifo, case=name, absorbed_snr2=float(inner(d, h, fP, PP) / hh),
                     max_dtpl_outside=float(np.max(np.abs(d))), bit_identical=bool(np.array_equal(tpl, base)))
            # chirp SNR^2 inside the resonance bands (upper bound of what any band could take)
            H = np.fft.rfft(h) / FS
            f = np.fft.rfftfreq(n, 1 / FS)
            P = np.interp(f, fP, PP)
            kb = np.zeros(len(f), bool)
            for lo, hi, _ in c.settings["bands"][ifo]:
                kb |= (f >= lo) & (f < hi)
            r["snr2_in_bands"] = float(4 * np.sum(np.abs(H[kb]) ** 2 / P[kb]) * (f[1] - f[0]) / hh)
            out["chirp"].append(r)
            print(r, flush=True)
    out["seconds"] = time.perf_counter() - t_start
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
