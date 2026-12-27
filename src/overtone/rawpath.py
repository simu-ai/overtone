"""Raw-data path: the LVK max-likelihood template subtracted from the raw GWOSC strain, no noise model.

Per event (:func:`process`), for H1 and L1 over the event's 4096 s file span (``data.load_event``, NaN gaps cropped):

1. template: the ``external_signal`` component on the raw strain (the LVK max-L sample, its calibration and one
   common amplitude refit; its PSD is the raw data's, 512 s ending 16 s before the protected window);
2. residual = strain - template;
3. whitening of the whole series with the residual's median-Welch PSD (4 s Hann segments, protected window
   excluded), 0 Hz to Nyquist, one FFT, no band-pass (:func:`whiten`; the ends are tapered over ``taper`` s first
   so the FFT's wrap stays at the ends);
4. the transient mask (:func:`overtone.combine.transient_mask`, merger zone kept) on the whitened residual.

Output (:func:`save`, :func:`load`): ``<EVENT>-raw.npz`` holding per detector the whitened residual over the whole
span as float16 (~31 MB per detector), the whitened residual and template within +-``half`` s as float32, the PSD;
``<EVENT>-raw_mask.json`` (the combine mask record) and ``<EVENT>-raw_summary.json`` (the reproduction check: the
template's matched-filter SNR per detector, the amplitude, the published and the sample's own network SNR).

Lines, mains wobble and every other noise feature stay in the residual; they widen the spread of post/pre
statistics but cannot fake a merger-locked effect, since fake merger times at random positions in the same hour see
them too."""
from __future__ import annotations

import json
import time
import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import numpy as np

VERSION = "1.1"   # 1.1: PSD stored as float64 (float32 underflowed strain PSDs ~1e-46 to 0)
HALF = 64.0          # s kept in float32 around the merger
TAPER = 4.0          # s of cos^2 taper at each end before whitening


def whiten(x, fs, ok, seconds=4.0, taper=TAPER):
    """(whitened x, f, psd): ``x`` whitened whole by its own median-Welch PSD over the samples ``ok``
    (pipeline.median_psd, pipeline.whiten_full), the first and last ``taper`` s tapered (cos^2) beforehand."""
    from overtone.pipeline import median_psd, whiten_full
    x = np.asarray(x, dtype=np.float64)
    f, P = median_psd(x, ok, fs, seconds)
    m = int(taper * fs)
    if m:
        r = np.sin(0.5 * np.pi * (np.arange(m) + 0.5) / m) ** 2
        x = x.copy()
        x[:m] *= r
        x[-m:] *= r[::-1]
    return whiten_full(x, fs, f, P), f, P


def mask_record(x, fs, t, protect, **settings):
    """The transient mask of one detector's whitened residual as a JSON-able dict (the combine masks' format)."""
    from overtone import combine
    m = combine.transient_mask(x, fs, t, **settings)
    w = m["window"]
    near, prot = np.abs(t) <= 32, (t >= protect[0]) & (t <= protect[1])
    return {"gates": [list(g) for g in m["gates"]], "taper": m["taper"], "zone": list(m["zone"]),
            "flags": m["flags"], "fraction_zeroed": m["fraction_zeroed"], "sigma": m["sigma"],
            "thresholds": m["thresholds"], "settings": dict(m["settings"]),
            "fraction_zeroed_32s": float(np.mean(1 - w[near])),
            "fraction_zeroed_protected": float(np.mean(1 - w[prot])) if prot.any() else 0.0,
            "n_flags": len(m["flags"]), "n_gates": len(m["gates"])}


def subtract(event, comp):
    """(residuals {ifo: array}, templates {ifo: array}, states) with ``comp`` (external_signal) fitted on ``event``."""
    states = comp.fit_event(event)
    res, tpl = {}, {}
    for ifo, seg in event.segments.items():
        st = states[ifo]
        h = np.zeros(seg.n)
        i0 = int(round(st.w_start * seg.fs))
        h[i0:i0 + len(st.waveform)] = st.waveform
        tpl[ifo] = h
        res[ifo] = seg.data - h
    return res, tpl, states


def process(name, out_dir, half=HALF, verbose=True):
    """Run the raw path on registered event ``name`` (overtone.data registry, PE file, pipeline.PUBLISHED) and
    write its three files into ``out_dir``. Returns the summary dict."""
    from overtone import pipeline
    from overtone.core import registry
    from overtone.data import load_event
    t_start = time.perf_counter()
    protect = pipeline.protect_for(name)
    try:
        event, cropped = load_event(name, protect=protect), False
    except ValueError as err:
        if verbose:
            print(f"{name}: {err}; cropping")
        event, cropped = load_event(name, protect=protect, crop_nans=True), True
    t_load = time.perf_counter() - t_start
    comp = registry.get("external_signal")({"event": name})
    w0, w1 = comp.settings["window"]
    comp.settings["window"] = (min(w0, protect[0] - 8.0), w1)     # as pipeline.run
    res, tpl, states = subtract(event, comp)
    arrays = {"event": name, "gps": float(event.gps), "protect": np.array(protect), "half": half,
              "version": VERSION}
    masks = {"event": name, "gps": event.gps, "protect": list(protect)}
    summ = {"event": name, "gps": event.gps, "protect": list(protect), "cropped": cropped, "version": VERSION,
            "t0": None, "duration": None}
    for ifo, seg in event.segments.items():
        t = seg.t0 + seg.times - event.gps
        ok = ~((t >= protect[0]) & (t <= protect[1]))
        x, f, P = whiten(res[ifo], seg.fs, ok)
        xt = pipeline.whiten_full(tpl[ifo], seg.fs, f, P)
        k = np.abs(t) <= half
        i0 = int(np.flatnonzero(k)[0])
        arrays.update({f"{ifo}_t0": float(seg.t0), f"{ifo}_fs": float(seg.fs), f"{ifo}_n": int(seg.n),
                       f"{ifo}_white16": np.clip(x, -65000, 65000).astype(np.float16),
                       f"{ifo}_near_start": i0, f"{ifo}_near": x[k].astype(np.float32),
                       f"{ifo}_template_near": xt[k].astype(np.float32),
                       **psd_arrays(ifo, f, P)})
        masks[ifo] = mask_record(x, seg.fs, t, protect)
        st = states[ifo]
        summ[f"snr_{ifo}"] = float(abs(st.snr))
        summ[f"snr_re_{ifo}"] = float(st.snr.real)
        summ[f"sigma_{ifo}"] = float(st.sigma)
        summ[f"max_abs_{ifo}"] = float(np.max(np.abs(x[ok])))
        summ[f"n_gates_{ifo}"] = masks[ifo]["n_gates"]
        summ[f"fraction_zeroed_{ifo}"] = masks[ifo]["fraction_zeroed"]
        summ["t0"], summ["duration"] = float(seg.t0), float(seg.n / seg.fs)
    st = next(iter(states.values()))
    samples, _ = comp._samples(event)
    p = samples[st.sample]
    summ.update(network_snr=float(np.hypot(summ["snr_H1"], summ["snr_L1"])), amplitude=float(st.amplitude),
                m1_det=float(st.m1), m2_det=float(st.m2), chi=float(st.chi), provenance=st.provenance,
                sample_network_mf_snr=(float(p["network_matched_filter_snr"])
                                       if "network_matched_filter_snr" in p.dtype.names else None),
                published=pipeline.PUBLISHED.get(name), load_seconds=t_load)
    pub = summ["published"] or {}
    summ["snr_ratio_published"] = summ["network_snr"] / pub["snr"] if pub.get("snr") else None
    summ["seconds"] = time.perf_counter() - t_start
    save(out_dir, name, arrays, masks, summ)
    return summ


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def save(out_dir, name, arrays, masks, summary):
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{name}-raw.npz", **arrays)
    (out_dir / f"{name}-raw_mask.json").write_text(json.dumps(_jsonable(masks), indent=1))
    (out_dir / f"{name}-raw_summary.json").write_text(json.dumps(_jsonable(summary), indent=1))


def psd_arrays(ifo, f, P) -> dict:
    """The PSD entries of a raw-path file, in float64: strain PSDs (~1e-46 /Hz) underflow float32 (v1.0 bug)."""
    return {f"{ifo}_psd_f": np.asarray(f, np.float64), f"{ifo}_psd": np.asarray(P, np.float64)}


def load(out_dir, name) -> dict:
    """{"event", "gps", "protect", "ifos", "mask", "summary", and per ifo: t0, fs, n, white (float32 whole span from
    the float16 copy), near / template_near (float32, from sample near_start), psd_f, psd (None for v1.0 files,
    whose float32 PSD underflowed)}."""
    from pathlib import Path
    out_dir = Path(out_dir)
    with np.load(out_dir / f"{name}-raw.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    ifos = sorted({k.split("_", 1)[0] for k in d if k.endswith("_white16")})
    out = {"event": str(d["event"]), "gps": float(d["gps"]), "protect": tuple(float(v) for v in d["protect"]),
           "ifos": ifos, "mask": json.loads((out_dir / f"{name}-raw_mask.json").read_text()),
           "summary": json.loads((out_dir / f"{name}-raw_summary.json").read_text())}
    for ifo in ifos:
        out[ifo] = {"t0": float(d[f"{ifo}_t0"]), "fs": float(d[f"{ifo}_fs"]), "n": int(d[f"{ifo}_n"]),
                    "white": d[f"{ifo}_white16"].astype(np.float32), "near_start": int(d[f"{ifo}_near_start"]),
                    "near": d[f"{ifo}_near"], "template_near": d[f"{ifo}_template_near"],
                    "psd_f": d[f"{ifo}_psd_f"], "psd": d[f"{ifo}_psd"]}
        if d[f"{ifo}_psd"].dtype == np.float32:          # v1.0 files: PSD underflowed to 0, unusable
            out[ifo]["psd"] = None
    return out
