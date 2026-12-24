"""Per event: LVK max-L (GWTC-2.1 XPHM) waveform vs our fitted template on our cleaned data.
Usage: compare.py EVENT  -> scratch/lvktemplate/<EVENT>_compare.json and _traces.npz"""
import json
import sys
import time
from dataclasses import replace

sys.path.insert(0, "/Users/thijs/Projects/overtone/docs/research/lvktemplate/code")
import numpy as np

import lvk
from overtone.core import Decomposition
from overtone.dsp import bandlimit
from overtone.models.signal.model import _condition, _series
from overtone.pipeline import leftover
from pycbc.filter import matched_filter, sigma, match
from pycbc.types import TimeSeries
from scipy.signal import welch

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/lvktemplate"
BANDS = ((20, 60), (60, 150), (150, 400), (20, 400))


class Shim:
    """dec with a replaced residual (leftover() reads event, components, states, residual)."""

    def __init__(self, dec, res):
        self.event, self.components, self.states, self._res = dec.event, dec.components, dec.states, res

    def residual(self, ifo):
        return self._res[ifo]


def prot_of(seg):
    m = [m for m in seg.masks if m.purpose == "protected"]
    return min(x.start for x in m), max(x.end for x in m)


def span(seg, x, gps):
    return _condition(_series(replace(seg, data=x), gps - 32, gps + 32))


def snr_stats(seg, gps, psd, data, h, flo=20.0):
    d, t = span(seg, data, gps), span(seg, h, gps)
    s = sigma(t, psd=psd, low_frequency_cutoff=flo)
    z = matched_filter(t, d, psd=psd, low_frequency_cutoff=flo).numpy()
    k = int(round(0.005 * seg.fs))
    lags = np.r_[np.arange(0, k + 1), np.arange(-k, 0)]
    zz = z[lags]
    j = int(np.argmax(np.abs(zz)))
    return {"sigma": float(s), "z0": complex(z[0]), "zmax": complex(zz[j]), "lag_ms": float(lags[j] / seg.fs * 1e3)}


def main(ev, calibrate=True):
    t0 = time.time()
    dec = Decomposition.load(f"/Users/thijs/Projects/overtone/data/runs/{ev}-generic-spin_smart_filters.pkl")
    event = dec.event
    s, meta = lvk.load(ev)
    p = s[np.argmax(s["log_likelihood"])]
    out = {"event": ev, "maxL": {k: float(p[k]) for k in ("mass_1", "mass_2", "chi_eff", "chi_p", "luminosity_distance",
                                                          "geocent_time", "log_likelihood", "network_matched_filter_snr",
                                                          "H1_matched_filter_abs_snr", "L1_matched_filter_abs_snr",
                                                          "H1_optimal_snr", "L1_optimal_snr")},
           "published_netmf_median": float(np.median(s["network_matched_filter_snr"]))}
    res_lvk, res_ours, traces = {}, {}, {}
    sig = dec.states["signal"]
    for ifo, seg in event.segments.items():
        clean = seg.data - dec.known_noise(ifo)
        ours = dec.signal(ifo)
        h, lost = lvk.strain_on_segment(p, meta["f_ref"], seg, event.gps, prot_of(seg), calibrate=calibrate)
        psd = sig[ifo].psd
        r = {"lost_outside_protected": lost}
        r["lvk_on_clean"] = snr_stats(seg, event.gps, psd, clean, h)
        r["ours_on_clean"] = snr_stats(seg, event.gps, psd, clean, ours)
        r["lvk_on_lvkres"] = snr_stats(seg, event.gps, psd, clean - h, h)      # refit on top of LVK
        r["ours_on_lvkres"] = snr_stats(seg, event.gps, psd, clean - h, ours)
        a, b = span(seg, ours, event.gps), span(seg, h, event.gps)
        so, sl = sigma(a, psd=psd, low_frequency_cutoff=20), sigma(b, psd=psd, low_frequency_cutoff=20)
        z = matched_filter(b, a, psd=psd, low_frequency_cutoff=20).numpy()
        r["overlap_fixed"] = complex(z[0] / so)                     # <ours, lvk>/(|ours||lvk|), no shift
        r["match_tp"] = float(match(a, b, psd=psd, low_frequency_cutoff=20)[0])
        r["amp_ratio_ours_over_lvk"] = float(so / sl)
        dd = span(seg, ours - h, event.gps)
        r["diff_snr"] = float(sigma(dd, psd=psd, low_frequency_cutoff=20))   # |ours - lvk| in SNR units
        out[ifo] = r
        res_lvk[ifo], res_ours[ifo] = clean - h, dec.residual(ifo)
        # whitened band energies in the merger window vs off-source
        mask = seg.fit_mask()
        nper = int(4 * seg.fs)
        f, pw = welch(clean[mask], fs=seg.fs, nperseg=nper, noverlap=nper // 2, average="median")
        n = seg.n
        S = np.interp(np.fft.rfftfreq(n, 1 / seg.fs), f, pw)
        wh = lambda x: np.fft.irfft(np.fft.rfft(x) / np.sqrt(S * seg.fs / 2), n)
        W = {"ours": wh(res_ours[ifo]), "lvk": wh(res_lvk[ifo]), "diff": wh(ours - h), "clean": wh(clean)}
        tp = seg.t0 + sig[ifo].t_peak
        tt = seg.t0 + np.arange(n) / seg.fs
        win = (tt >= tp - 0.15) & (tt < tp + 0.05)
        L = int(win.sum())
        rng = np.random.default_rng(1)
        pa, pb = prot_of(seg)
        starts = rng.integers(int(64 * seg.fs), n - int(64 * seg.fs), 4000)
        starts = starts[(tt[starts] + 0.2 < pa - 1) | (tt[starts] > pb + 1)]
        en = {}
        for lo, hi in BANDS:
            for key in ("ours", "lvk", "diff"):
                y = bandlimit(W[key], seg.fs, lo, hi)
                e = float(np.sum(y[win] ** 2))
                if key == "diff":
                    en[f"{key}_{lo}-{hi}"] = e
                    continue
                c = np.cumsum(np.r_[0, y ** 2])
                null = c[starts + L] - c[starts]
                en[f"{key}_{lo}-{hi}"] = {"E_over_median": e / float(np.median(null)),
                                          "p": float((1 + np.sum(null >= e)) / (1 + len(null)))}
        r["window_energy"] = en
        k = (tt >= tp - 0.6) & (tt < tp + 0.2)
        traces[ifo] = {key: bandlimit(W[key], seg.fs, 20, 400)[k] for key in W}
        traces[ifo]["t"] = tt[k] - tp
        print(ev, ifo, "done", round(time.time() - t0), flush=True)
    t1 = time.time()
    out["leftover_ours"] = leftover(Shim(dec, res_ours))
    t2 = time.time()
    out["leftover_lvk"] = leftover(Shim(dec, res_lvk))
    out["leftover_seconds"] = t2 - t1
    tag = "" if calibrate else "_nocal"
    json.dump(out, open(f"{OUT}/{ev}{tag}_compare.json", "w"), indent=1, default=lambda c: [c.real, c.imag])
    np.savez(f"{OUT}/{ev}{tag}_traces.npz", **{f"{i}_{k}": v for i, d in traces.items() for k, v in d.items()})
    print(ev, "total", round(time.time() - t0), "leftover s", round(t2 - t1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], calibrate="--nocal" not in sys.argv)
