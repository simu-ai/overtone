"""The smart-filters pipeline as one call per event, and a per-event summary of the finished run.

Two configurations (``config``):

- ``"generic"`` (default): no per-event or per-run tuning. Every line list comes from the data or a run catalogue,
  every model is gated for presence: response reference lines from the violin census, mains tracked only where the
  60 Hz line is strong enough (presence gate), calibration lines from the observing run's catalogue with a
  presence gate, the resonance census over 15-2040 Hz with no fixed bands and its exclusions built from the mains,
  calibration and comb states, the signal's auto mass search, and a protected window scaled with the catalogue
  chirp mass (decided before any fit). Research: docs/research/2026-12-23-multi-event.md ("generic configuration").
- ``"gw150914"``: the ``Notebooks/smart_filters.ipynb`` configuration (component order, the resonance census over
  the violin regions excluding the calibration footprint, the O1 line lists), with the auto mass search; the mains
  and calibration presence gates switched off (their v1.3 / v1.1 behaviour).

The summary metrics are the notebooks' own definitions (smart_filters.ipynb sections 3c, 4, 6, 7;
smart_filters_gallery.ipynb section 2).
"""
from __future__ import annotations

import time
import warnings

import numpy as np

NAMES = ("response", "mains", "calibration", "comb", "resonance", "signal")
BANDS = ((15, 60), (60, 300), (300, 1000), (1000, 2000))

#: GWTC-2.1-confident medians from the GWOSC event API (source frame; detector frame = source x (1 + z)); dt_ms: the
#: H1 - L1 arrival time from the discovery papers (docs/research/2026-12-24-delaysign.md)
PUBLISHED = {
    "GW150914": dict(m1=34.6, m2=30.0, z=0.10, snr=26.0, chi_eff=-0.04, dt_ms=6.9),
    "GW151226": dict(m1=14.2, m2=7.5, z=0.10, snr=12.7, chi_eff=0.20, dt_ms=1.1),
    "GW170104": dict(m1=28.7, m2=20.8, z=0.22, snr=13.8, chi_eff=-0.04, dt_ms=-3.0),
    "GW170814": dict(m1=30.9, m2=24.9, z=0.13, snr=17.7, chi_eff=0.08, dt_ms=8.0),
    "GW190412": dict(m1=31.0, m2=8.0, z=0.15, snr=17.9, chi_eff=0.20),   # IAS-O3a entry (latest on GWOSC)
    "GW190521": dict(m1=98.4, m2=57.2, z=0.56, snr=14.3, chi_eff=-0.14),
}


GENERIC_CENSUS = ((15.0, 2040.0),)


def settings_for(config: str = "generic", workers: int = 8, drop: tuple[str, ...] = ()) -> dict:
    """Per-component settings of a configuration (see the module docstring)."""
    from overtone.core import registry
    if config == "gw150914":
        footprint = {ifo: registry.get("calibration")().footprint(ifo).bands for ifo in ("H1", "L1")}
        return {"resonance": {"census": True, "workers": workers, "exclude": footprint},
                "mains": {"presence": None}, "calibration": {"presence_alpha": None},
                "signal": {"mass_grid": "auto"}}
    if config != "generic":
        raise ValueError(f"unknown configuration {config!r}")
    from overtone.models.calibration.model import catalogue
    from overtone.models.resonance.model import VIOLIN_REGIONS
    # comb teeth never fitted: the violin families, and +-10 mHz around every catalogue calibration line of any run
    comb_exclude = {ifo: tuple(VIOLIN_REGIONS) + tuple((f - 0.01, f + 0.01) for f in catalogue(ifo, None))
                    for ifo in ("H1", "L1")}
    return {"response": {"reference_lines": "census"},
            "comb": {"combs": {}, "search": {}, "exclude": comb_exclude},
            "calibration": {"frequencies": "auto"},
            "resonance": {"census": True, "workers": workers, "bands": {}, "census_regions": GENERIC_CENSUS,
                          "census_max_group": 0.6,
                          "exclude_from": tuple(n for n in ("mains", "calibration", "comb") if n not in drop)},
            "signal": {"mass_grid": "auto"}}


def components(workers: int = 8, drop: tuple[str, ...] = (), config: str = "generic"):
    """The six components in their configuration's settings; ``drop``: names left out (variant runs only)."""
    from overtone.core import registry
    settings = settings_for(config, workers, drop)
    return [registry.get(n)(settings.get(n)) for n in NAMES if n not in drop]


def catalogue_chirp_mass(name: str) -> float | None:
    """Detector-frame chirp mass from the catalogue (PUBLISHED), or None for an unknown event."""
    from overtone.models.signal.model import chirp_mass
    pub = PUBLISHED.get(name)
    return None if pub is None else chirp_mass(pub["m1"], pub["m2"]) * (1 + pub["z"])


def protect_for(name: str, config: str = "generic") -> tuple[float, float]:
    """The protected window of ``name``: generic, scaled with the catalogue chirp mass (signal.protect_window);
    gw150914, the fixed -4 ... +1 s."""
    from overtone.models.signal.model import protect_window
    if config == "gw150914":
        return (-4.0, 1.0)
    mc = catalogue_chirp_mass(name)
    if mc is None:
        warnings.warn(f"{name}: no catalogue chirp mass; protected window for the lightest auto-search binary")
    return protect_window(mc)


def run(name: str, max_passes: int = 4, workers: int = 8, verbose: bool = True, drop: tuple[str, ...] = (),
        config: str = "generic"):
    """Load ``name`` (cropping NaN gaps), refine, and return (decomposition, info dict with timings and warnings)."""
    from overtone.core import refine
    from overtone.data import load_event

    t_start = time.perf_counter()
    protect = protect_for(name, config)
    try:
        event, cropped = load_event(name, protect=protect), False
    except ValueError as err:                       # NaNs inside the span: longest clean span around the merger
        if verbose:
            print(f"{name}: {err}; cropping")
        event, cropped = load_event(name, protect=protect, crop_nans=True), True
    t_load = time.perf_counter() - t_start
    comps = components(workers, drop, config)
    for c in comps:                                 # the signal's data window covers the protected window
        if c.name == "signal":
            w0, w1 = c.settings["window"]
            c.settings["window"] = (min(w0, protect[0] - 8.0), w1)
    fit_seconds = {c.name: [] for c in comps}
    for c in comps:
        def timed(ev, previous=None, context=None, _fit=c.fit_event, _name=c.name):
            t = time.perf_counter()
            out = _fit(ev, previous, context) if context is not None else _fit(ev, previous)
            fit_seconds[_name].append(time.perf_counter() - t)
            return out
        c.fit_event = timed
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
        t = time.perf_counter()
        dec = refine(event, comps, max_passes=max_passes,
                     callback=(lambda r: print(f"pass {r.index}: {r.seconds:5.1f} s", flush=True)) if verbose else None)
        t_fit = time.perf_counter() - t
    seg = event.segments["H1"]
    info = {"event": name, "gps": event.gps, "t0": seg.t0, "duration": seg.duration, "cropped": cropped,
            "dropped": list(drop), "config": config, "protect": list(protect), "load_seconds": t_load, "fit_seconds": t_fit, "passes": len(dec.history), "converged": bool(dec.converged),
            "component_seconds": {k: float(np.sum(v)) for k, v in fit_seconds.items()},
            "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught
                                if "swiglal" not in str(w.message)})}
    return dec, info


# ---------------------------------------------------------------- metrics (the notebooks' definitions)

def psd64(x, seg, gps, t_skip=30.0):
    """64 s Hann, half-overlap, median-averaged PSD leaving out +-t_skip around the merger (smart_filters 3c)."""
    from scipy.signal._spectral_py import _median_bias
    n = int(64 * seg.fs)
    w = np.hanning(n)
    norm = seg.fs * (w ** 2).sum()
    tm = gps - seg.t0
    P = [2 * np.abs(np.fft.rfft((x[s:s + n] - x[s:s + n].mean()) * w)) ** 2 / norm
         for s in range(0, seg.n - n + 1, n // 2)
         if not (s + n > (tm - t_skip) * seg.fs and s < (tm + t_skip) * seg.fs)]
    return np.fft.rfftfreq(n, 1 / seg.fs), np.median(P, axis=0) / _median_bias(len(P))


def bns_range(f, P, fmin=10.0, m1=1.4, m2=1.4):
    """BNS inspiral range [Mpc]: SNR 8, Newtonian, sky-averaged, no cosmology (smart_filters 3c)."""
    G, c, Ms, Mpc = 6.674e-11, 2.998e8, 1.989e30, 3.0857e22
    M, mc = (m1 + m2) * Ms, (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 * Ms
    s = (f >= fmin) & (f <= c ** 3 / (6 ** 1.5 * np.pi * G * M))
    A = np.sqrt(5 / 24) * np.pi ** (-2 / 3) * (G * mc / c ** 3) ** (5 / 6) * c
    return float(np.sqrt(4 * (f[1] - f[0]) * np.sum(A ** 2 * f[s] ** (-7 / 3) / P[s])) / 8 / 2.2648 / Mpc)


def cells64(x, fs, t_c, seconds=64.0):
    """64 s x 1/64 Hz Hann cells over the 4 Hz time-independent reference (gallery, uniformity metric)."""
    from scipy.ndimage import median_filter
    n = int(seconds * fs)
    m = len(x) // n
    w = np.hanning(n)
    P = np.array([np.abs(np.fft.rfft(x[i * n:(i + 1) * n] * w)) ** 2 for i in range(m)]) * 2 / (fs * np.sum(w ** 2))
    t = (np.arange(m) + 0.5) * seconds
    good = (t + seconds / 2 < t_c - 30) | (t - seconds / 2 > t_c + 30)
    f = np.fft.rfftfreq(n, 1 / fs)
    S = median_filter(np.median(P[good], axis=0) / np.log(2), size=int(4.0 / (f[1] - f[0])) | 1, mode="nearest")
    return f, P[good] / np.where(S > 0, S, np.inf)


def coloured_noise(x, fs, seed=0, seconds=64.0):
    """Gaussian noise with x's smooth (4 Hz running-median) PSD (gallery, uniformity null)."""
    from scipy.ndimage import median_filter
    nn, n = int(seconds * fs), len(x)
    w = np.hanning(nn)
    P = np.array([np.abs(np.fft.rfft(x[i * nn:(i + 1) * nn] * w)) ** 2 for i in range(n // nn)]) * 2 / (fs * np.sum(w ** 2))
    f = np.fft.rfftfreq(nn, 1 / fs)
    S = median_filter(np.median(P, axis=0) / np.log(2), size=int(4.0 / (f[1] - f[0])) | 1, mode="nearest")
    fN = np.fft.rfftfreq(n, 1 / fs)
    rng = np.random.default_rng(seed)
    X = (rng.standard_normal(len(fN)) + 1j * rng.standard_normal(len(fN))) * np.sqrt(np.interp(fN, f, S) * fs * n / 4)
    X[0] = 0
    return np.fft.irfft(X, n)


def uniformity(dec):
    """Per ifo, band and series (raw, residual, Gaussian null): hour-mean excess [Hz-eq], significant 1/64 Hz bins
    (hour mean z > 1.75) and the z > 10 cell rate over its Gaussian expectation e^-10."""
    event = dec.event
    rows = []
    for ifo, seg in event.segments.items():
        t_c = event.gps - seg.t0
        res = dec.residual(ifo)
        for label, x in (("raw", seg.data), ("residual", res), ("null", coloured_noise(res, seg.fs))):
            f, Z = cells64(x, seg.fs, t_c)
            df = f[1] - f[0]
            for lo, hi in BANDS:
                k = (f >= lo) & (f < hi)
                zm = Z[:, k].mean(axis=0)
                rows.append({"ifo": ifo, "band": f"{lo}-{hi}", "data": label,
                             "excess_hz_eq": float(np.sum(zm - 1) * df), "significant_bins": int(np.sum(zm > 1.75)),
                             "z10_ratio": float(np.mean(Z[:, k] > 10) / np.exp(-10))})
    return rows


def whitened(xs, fs, mask, band=(30, 350)):
    """Whiten every array in xs with the 4 s median-Welch ASD of xs[0] over mask, then band-pass (smart_filters 6)."""
    from scipy.signal import welch
    from overtone.dsp import bandlimit
    nper = int(4 * fs)
    f, p = welch(xs[0][mask], fs=fs, nperseg=nper, noverlap=nper // 2, average="median")
    n = len(xs[0])
    s = np.interp(np.fft.rfftfreq(n, 1 / fs), f, p)
    return [bandlimit(np.fft.irfft(np.fft.rfft(x) / np.sqrt(s * fs / 2), n), fs, *band) for x in xs]


def merger_checks(dec, window=(-0.3, 0.1)):
    """Residual at the merger: projection of the whitened residual on the whitened template over ``window`` (as a
    fraction of the template: 0 = all signal taken, -1 = none), and the H1-L1 coherence statistic and p-value of
    the strain with known noise removed and of the residual (smart_filters 7)."""
    from overtone.diagnostics import coherence
    event = dec.event
    out = {}
    for ifo, seg in event.segments.items():
        clean = seg.data - dec.known_noise(ifo)
        r, m = whitened([clean, dec.residual(ifo), dec.signal(ifo)], seg.fs, seg.fit_mask())[1:]
        t = seg.t0 + seg.times - event.gps
        k = (t >= window[0]) & (t <= window[1])
        out[f"projection_{ifo}"] = float(np.sum(r[k] * m[k]) / np.sum(m[k] ** 2))
    fs = event.segments["H1"].fs
    t_c = event.gps - event.segments["H1"].t0
    for label, xs in (("known_noise_removed", [event.segments[i].data - dec.known_noise(i) for i in ("H1", "L1")]),
                      ("residual", [dec.residual(i) for i in ("H1", "L1")])):
        c = coherence(*xs, fs, t_c)
        out[f"coherence_{label}"] = float(c["stat"])
        out[f"coherence_p_{label}"] = float(c["p_value"])
    return out


#: the leftover check's template family: chirp mass x factor of the fitted one, mass ratio, aligned spin (plus the
#: fitted point). Wide in q and chi because they are degenerate with each other (a mismatched fit sits elsewhere).
LEFTOVER_FAMILY = ((0.97, 1.0, 1.03), (1.0, 0.75, 0.55, 0.4, 0.25), (-0.2, 0.0, 0.2, 0.4, 0.6))


def leftover(dec, half=256.0, window=0.005, family=LEFTOVER_FAMILY):
    """Signal left in the residual at the merger: matched-filter each residual (+-``half`` s around the merger) with a
    template family about the fitted point, and compare with the same statistic at off-source times.

    Statistics, each maximised over the family and over a time window: per detector, max |z| within ``window`` +
    max_delay of the time; network, max over t of |z_ref(t)|^2 + max_{|dt| <= max_delay} |z_other(t + dt)|^2 within
    ``window`` (the signal model's joint statistic). On-source: the window about the fitted merger (mean of the
    detectors' fitted peaks). Null: the same statistic in every non-overlapping window whose template support stays
    clear of the protected window. p = (1 + #null >= observed) / (1 + n_null). The PSD is the residual's own
    (the signal model's ``_psd`` on the residual: 512 s before the protected window)."""
    from dataclasses import replace
    from pycbc.filter import matched_filter
    from overtone.models.signal.model import (SNR_EDGE, _condition, _masses, _series, chirp_mass, inband_duration)
    from scipy.ndimage import maximum_filter1d
    event = dec.event
    comp = next(c for c in dec.components if c.name == "signal")
    sig = dec.states["signal"]
    ifos = list(event.segments)
    ref = sig[ifos[0]]
    m1, m2, chi = ref.m1, ref.m2, float(getattr(ref, "chi", 0.0))
    mc, q = chirp_mass(m1, m2), m2 / m1
    points = {(m1, m2, chi)}
    for fm in family[0]:
        for qq in family[1]:
            for cc in family[2]:
                points.add(_masses(mc * fm, qq) + (float(cc),))
    data, psds = {}, {}
    for ifo, seg in event.segments.items():
        rseg = replace(seg, data=dec.residual(ifo))
        data[ifo] = _condition(_series(rseg, event.gps - half, event.gps + half))
        psds[ifo] = comp._psd(rseg, event.gps, data[ifo].delta_f, len(data[ifo]) // 2 + 1)
    starts = {float(d.start_time) for d in data.values()}
    lens = {len(d) for d in data.values()}
    if len(starts) > 1 or len(lens) > 1:
        raise ValueError("leftover: the detectors' residual spans differ")
    dt = float(data[ifos[0]].delta_t)
    hd = int(np.floor(comp.settings["max_delay"] / dt + 1e-9))
    nw = int(round(2 * window / dt))                    # samples per window
    t_on = float(np.mean([event.segments[i].t0 + sig[i].t_peak for i in ifos]))
    zmax = {ifo: None for ifo in ifos}
    netmax = None
    used, longest = 0, 0.0
    t_first = None
    for m_1, m_2, c in sorted(points):
        try:
            snrs = comp._snr(m_1, m_2, data, psds, c)
        except (RuntimeError, ValueError):
            continue
        used += 1
        longest = max(longest, inband_duration(chirp_mass(m_1, m_2), comp.settings["f_lower"]))
        a = {i: np.abs(z.numpy()) for i, (z, _) in snrs.items()}
        t0 = float(snrs[ifos[0]][0].start_time)
        if t_first is None:                             # window grid: one window centred on t_on
            t_first = t0
            k0 = int(round((t_on - t0) / dt)) - nw // 2
            k0 = k0 % nw
            nb = (len(a[ifos[0]]) - k0) // nw
        net = a[ifos[0]] ** 2
        for i in ifos[1:]:
            net = net + maximum_filter1d(a[i] ** 2, 2 * hd + 1, mode="constant", cval=0.0)
        b = net[k0:k0 + nb * nw].reshape(nb, nw).max(axis=1)
        netmax = b if netmax is None else np.maximum(netmax, b)
        for i in ifos:
            wide = maximum_filter1d(a[i], 2 * hd + 1, mode="constant", cval=0.0)
            b = wide[k0:k0 + nb * nw].reshape(nb, nw).max(axis=1)
            zmax[i] = b if zmax[i] is None else np.maximum(zmax[i], b)
    if not used:
        raise ValueError("leftover: no template of the family could be generated")
    centres = t_first + (k0 + nw * (np.arange(nb) + 0.5)) * dt
    on = int(np.argmin(np.abs(centres - t_on)))
    prot = [m for seg in event.segments.values() for m in seg.masks if m.purpose == "protected"]
    p0 = min(m.start for m in prot) if prot else event.gps - 4
    p1 = max(m.end for m in prot) if prot else event.gps + 1
    # a window at T uses data [T - template duration, T + 1 s]; keep the protected window and the wrapped
    # filter start (one template duration after the first valid sample) out of it
    clear = ((centres + window + 1.0 < p0) | (centres - window - longest - 1.0 > p1)) & \
            (centres - window - longest - 1.0 > t_first)
    null = np.flatnonzero(clear)
    out = {"leftover_family": used, "leftover_null_n": int(len(null)),
           "leftover_rho2": float(netmax[on]),
           "leftover_p": float((1 + np.sum(netmax[null] >= netmax[on])) / (1 + len(null))),
           "leftover_rho2_null_q99": float(np.quantile(netmax[null], 0.99)),
           "leftover_rho2_null_median": float(np.median(netmax[null]))}
    for i in ifos:
        out[f"leftover_z_{i}"] = float(zmax[i][on])
        out[f"leftover_p_{i}"] = float((1 + np.sum(zmax[i][null] >= zmax[i][on])) / (1 + len(null)))
        out[f"leftover_z_null_q99_{i}"] = float(np.quantile(zmax[i][null], 0.99))
    return out


def components_found(dec):
    """What each component found, per ifo (compact, JSON-able)."""
    from overtone.diagnostics import response_summary
    from overtone.dsp import line_excess
    event = dec.event
    out = {}
    resp = response_summary(dec)
    for ifo, seg in event.segments.items():
        d = {}
        r = resp[resp.ifo == ifo].iloc[0]
        d["response"] = {"lines": [round(f, 3) for f in r["lines"]], "g_rms": float(r["g_rms"]),
                         "g_merger": float(r["g_merger"])}
        ms = dec.states["mains"][ifo] if "mains" in dec.states else None
        params = getattr(ms, "params", {}) or {}
        env = params.get("envelope", {}) or {}
        d["mains"] = {"harmonics": [int(n) for n in getattr(ms, "harmonics", ())],
                      "presence": params.get("presence"),
                      "extra_harmonics": sorted(int(h.n) for h in params.get("extra", [])),
                      "envelope": {str(n): sorted((v or {}).get("params", {}) or {}) for n, v in env.items()}}
        raw, res = seg.data, dec.residual(ifo)
        d["calibration"] = [{"f": round(l.frequency, 4), "amp": float(abs(l.amplitude)),
                             "present": bool(getattr(l, "present", True)),
                             "presence_z": float(getattr(l, "presence_z", float("nan"))),
                             "gated": bool(l.gate is not None and l.gate.passed),
                             "excess_raw": float(line_excess(raw, seg.fs, l.frequency)),
                             "excess_residual": float(line_excess(res, seg.fs, l.frequency))}
                            for l in dec.states["calibration"][ifo].lines]
        d["comb"] = [{"name": c.name, "present": bool(c.present), "teeth": int(len(c.k)),
                      "stack_z": float(c.stack_z) if c.stack_z is not None else None}
                     for c in dec.states["comb"][ifo].combs]
        st = dec.states["resonance"][ifo]
        T = st.n / st.fs
        d["resonance_fixed"] = [{"band": f"{b.lo:.2f}-{b.hi:.2f}",
                                 "modes": [round(float(b.j0 / T + v), 4) for v in b.fit.nu] if b.fit else [],
                                 "power_hz_eq": [round(float(p), 3) for p in b.fit.power] if b.fit else []}
                                for b in st.bands if b.source == "setting"]
        c = st.census
        cb = [b for b in st.bands if b.source == "census"]
        d["resonance_census"] = {"bands_found": len(c.bands) if c else 0, "bands_fitted": len(cb),
                                 "with_modes": sum(b.fit is not None for b in cb),
                                 "modes": sum(len(b.fit.nu) for b in cb if b.fit is not None)}
        out[ifo] = d
    return out


def summarise(dec, info=None):
    """The per-event summary (JSON-able dict)."""
    from overtone.diagnostics import line_spectrum, report
    event = dec.event
    out = dict(info or {})
    out["event"] = event.name
    # sensitivity
    for ifo, seg in event.segments.items():
        f, P0 = psd64(seg.data, seg, event.gps)
        _, P1 = psd64(dec.residual(ifo), seg, event.gps)
        out[f"bns_raw_{ifo}"], out[f"bns_residual_{ifo}"] = bns_range(f, P0), bns_range(f, P1)
    # signal
    sig = dec.states["signal"]
    for ifo, s in sig.items():
        out[f"snr_{ifo}"] = float(abs(s.snr))
        out[f"t_peak_{ifo}"] = float(event.segments[ifo].t0 + s.t_peak)
    out["m1_det"], out["m2_det"] = float(sig["H1"].m1), float(sig["H1"].m2)
    out["chi"] = float(getattr(sig["H1"], "chi", 0.0))
    out["network_snr"] = float(np.hypot(abs(sig["H1"].snr), abs(sig["L1"].snr)))
    out["dt_ms"] = float(1e3 * (sig["H1"].t_peak + event.segments["H1"].t0 - sig["L1"].t_peak - event.segments["L1"].t0))
    pub = PUBLISHED.get(event.name)
    if pub:
        out["published"] = {**pub, "m1_det": pub["m1"] * (1 + pub["z"]), "m2_det": pub["m2"] * (1 + pub["z"])}
    out.update(merger_checks(dec))
    out.update(leftover(dec))
    # lines and Gaussianity
    rep = report(dec)
    out["report"] = rep.replace({np.nan: None}).to_dict(orient="records")
    for ifo, seg in event.segments.items():
        spec = line_spectrum(dec.residual(ifo)[seg.fit_mask()], seg.fs, fftlength=16.0)
        spec = spec[(spec.f >= 20) & (spec.f <= 2000)]
        top = spec.loc[spec.ratio.idxmax()]
        out[f"top_line_{ifo}"] = {"f": float(top.f), "ratio": float(top.ratio)}
    out["uniformity"] = uniformity(dec)
    out["components"] = components_found(dec)
    return out


# ---------------------------------------------------------------- full-band whitened residual (stacking input)

def residual_psd(dec, ifo, seconds=4.0):
    """PSD of the residual itself: median Welch (``seconds`` Hann segments, half overlap) over the unprotected
    samples only (segments touching the protected window are dropped). Returns (f, psd)."""
    from scipy.signal._spectral_py import _median_bias
    seg = dec.event.segments[ifo]
    x, ok = dec.residual(ifo), seg.fit_mask()
    n = int(seconds * seg.fs)
    w = np.hanning(n)
    norm = seg.fs * (w ** 2).sum()
    P = [2 * np.abs(np.fft.rfft((x[s:s + n] - x[s:s + n].mean()) * w)) ** 2 / norm
         for s in range(0, seg.n - n + 1, n // 2) if ok[s:s + n].all()]
    return np.fft.rfftfreq(n, 1 / seg.fs), np.median(P, axis=0) / _median_bias(len(P))


def whiten_full(x, fs, f, psd):
    """Whiten ``x`` (whole segment, one FFT) by ``psd`` interpolated to its frequencies: 0 Hz to Nyquist, no band-pass.
    White noise of PSD ``psd`` comes out with unit variance per sample."""
    n = len(x)
    s = np.interp(np.fft.rfftfreq(n, 1 / fs), f, psd)
    X = np.fft.rfft(x) / np.sqrt(s * fs / 2)
    X[0] = 0.0
    return np.fft.irfft(X, n)


def whitened_residual(dec, half=32.0):
    """Full-band whitened residual, template and known-noise-removed strain, +-``half`` s around the merger, per
    ifo, all whitened by the residual's own PSD (protected window excluded). JSON-free dict of arrays."""
    event = dec.event
    out = {"gps": event.gps, "event": event.name}
    for ifo, seg in event.segments.items():
        f, P = residual_psd(dec, ifo)
        t = seg.t0 + seg.times - event.gps
        k = np.abs(t) <= half
        res = whiten_full(dec.residual(ifo), seg.fs, f, P)
        out[f"{ifo}_residual_full"] = res          # kept whole for the statistics below; cropped on save
        out[f"{ifo}_t"] = t
        out[f"{ifo}_k"] = k
        out[f"{ifo}_template"] = whiten_full(dec.signal(ifo), seg.fs, f, P)
        out[f"{ifo}_clean"] = whiten_full(seg.data - dec.known_noise(ifo), seg.fs, f, P)
        out[f"{ifo}_asd_f"], out[f"{ifo}_asd"] = f, np.sqrt(P)
        out["fs"] = seg.fs
    return out


FULL_BANDS = ((0, 15), (15, 60), (60, 300), (300, 1000), (1000, 1700), (1700, 2048))


def fullband_stats(dec, wr=None):
    """Flatness and Gaussianity of the whitened full-band residual per ifo. Off-source: the hour outside +-30 s of
    the merger and 8 s from the ends; on-source: -0.5 ... +0.2 s. Flatness: mean whitened PSD (4 s median Welch over
    the off-source hour, and 4 s mean Welch over +-32 s without the protected window) per band; 1 = white."""
    from scipy.signal import welch
    from scipy.stats import kurtosis
    wr = wr or whitened_residual(dec)
    fs = wr["fs"]
    out = {}
    for ifo, seg in dec.event.segments.items():
        x, t = wr[f"{ifo}_residual_full"], wr[f"{ifo}_t"]
        off = (np.abs(t) > 30) & (seg.times > 8) & (seg.times < seg.duration - 8)
        on = (t >= -0.5) & (t <= 0.2)
        near = (np.abs(t) <= 32) & seg.fit_mask()
        d = {"std_off": float(np.std(x[off])), "kurtosis_off": float(kurtosis(x[off])),
             "frac_5sigma_off": float(np.mean(np.abs(x[off]) > 5)), "expected_5sigma": 5.733e-7,
             "std_on": float(np.std(x[on])), "kurtosis_on": float(kurtosis(x[on])),
             "max_abs_on": float(np.max(np.abs(x[on]))), "std_near": float(np.std(x[near]))}
        nper = int(4 * fs)
        # off-source: contiguous runs, median Welch per 4 s segment of the masked series (segments with a gap skipped)
        segs = [x[s:s + nper] for s in range(0, len(x) - nper + 1, nper // 2) if off[s:s + nper].all()]
        w = np.hanning(nper)
        P = np.median([np.abs(np.fft.rfft(s * w)) ** 2 for s in segs], axis=0) * 2 / (fs * (w ** 2).sum()) / np.log(2) * (fs / 2)
        f = np.fft.rfftfreq(nper, 1 / fs)
        segs_n = [x[s:s + nper] for s in range(0, len(x) - nper + 1, nper // 2) if near[s:s + nper].all()]
        Pn = np.mean([np.abs(np.fft.rfft(s * w)) ** 2 for s in segs_n], axis=0) * 2 / (fs * (w ** 2).sum()) * (fs / 2)
        for lo, hi in FULL_BANDS:
            k = (f >= max(lo, 0.5)) & (f < hi)
            d[f"flat_off_{lo}-{hi}"] = float(np.mean(P[k]))
            d[f"flat_near_{lo}-{hi}"] = float(np.mean(Pn[k]))
        out[ifo] = d
    return out


def save_whitened(dec, path, wr=None):
    """Save the +-32 s whitened full-band residual (and template, known-noise-removed strain, ASD, fs) as npz."""
    wr = wr or whitened_residual(dec)
    arrays = {"gps": wr["gps"], "fs": wr["fs"], "event": wr["event"]}
    for ifo in dec.event.segments:
        k = wr[f"{ifo}_k"]
        arrays[f"{ifo}_t"] = wr[f"{ifo}_t"][k]
        arrays[f"{ifo}_residual"] = wr[f"{ifo}_residual_full"][k]
        arrays[f"{ifo}_template"] = wr[f"{ifo}_template"][k]
        arrays[f"{ifo}_clean"] = wr[f"{ifo}_clean"][k]
        arrays[f"{ifo}_asd_f"], arrays[f"{ifo}_asd"] = wr[f"{ifo}_asd_f"], wr[f"{ifo}_asd"]
    np.savez_compressed(path, **arrays)
