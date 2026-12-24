"""Quick look: is the 15-100 Hz excess in the +-32 s whitened residual around the merger real?

Per detector-event: whiten (raw, raw - known noise, residual) by the hour's median-based residual PSD (pipeline.residual_psd,
as the notebook), take 4 s Hann periodograms on a 2 s grid, and compute the notebook's "near" statistic (mean Welch over
the 4 s segments fully inside +-32 s minus the 5 s protected hole) for the on-source window and for every 64 s off-source
window of the hour with a fake hole at the same relative position. Rank p-values, Fisher and stacked-mean combination,
time profile, whitening variants. Saves a pickle of everything to the scratch dir.

uv run python docs/research/lowbump/code/lowbump.py
"""
import pickle
import sys
import warnings

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import fftconvolve

warnings.filterwarnings("ignore")
from overtone.core import Decomposition  # noqa: E402
from overtone.data import DATA_DIR  # noqa: E402
from overtone.pipeline import residual_psd, whiten_full  # noqa: E402

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/lowbump"
EVENTS = ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521"]
BANDS = ((15, 30), (30, 60), (60, 100))
FMAX = 130.0
SEC = 4.0


def periodograms(x, fs):
    """4 s Hann periodograms (one-sided, whitened units: white unit-variance -> 1) on a 2 s grid, f <= FMAX."""
    n = int(SEC * fs)
    w = np.hanning(n)
    f = np.fft.rfftfreq(n, 1 / fs)
    kf = f <= FMAX
    starts = np.arange(0, len(x) - n + 1, n // 2)
    P = np.empty((len(starts), kf.sum()), np.float32)
    for i, s in enumerate(starts):
        P[i] = (np.abs(np.fft.rfft(x[s:s + n] * w)) ** 2)[kf] * 2 / (fs * (w ** 2).sum()) * (fs / 2)
    return f[kf], starts, P


def stats(f, Pmean):
    d = {f"{lo}-{hi}": float(Pmean[(f >= lo) & (f < hi)].mean()) for lo, hi in BANDS}
    k = (f >= 15) & (f < 100)
    rm = median_filter(Pmean, size=int(10 / (f[1] - f[0])) | 1, mode="nearest")
    d["runmed_max"] = float(rm[k].max())
    d["runmed_fmax"] = float(f[k][np.argmax(rm[k])])
    return d


def window_stats(f, starts, P, fs, centre_s, hole, half=32.0):
    """Mean Welch over 4 s segments fully inside [centre-half, centre+half] and not touching [centre+hole0, centre+hole1)."""
    n = int(SEC * fs)
    a, b = starts / fs, (starts + n) / fs
    ok = (a >= centre_s - half) & (b <= centre_s + half) & ((b <= centre_s + hole[0]) | (a >= centre_s + hole[1]))
    return stats(f, P[ok].mean(axis=0)), int(ok.sum())


def fir_whiten(x, fs, f, psd, seconds=4.0):
    """Short FIR whitening: 1/sqrt(PSD) kernel truncated to `seconds` (Tukey), applied by convolution."""
    n = int(seconds * fs)
    ff = np.fft.rfftfreq(n, 1 / fs)
    s = np.interp(ff, f, psd)
    H = 1 / np.sqrt(s * fs / 2)
    H[0] = 0
    h = np.fft.irfft(H, n)
    h = np.roll(h, n // 2)
    from scipy.signal.windows import tukey
    h *= tukey(n, 0.5)
    return fftconvolve(x, h, mode="same")


def mean_psd(dec, ifo, seconds=4.0):
    seg = dec.event.segments[ifo]
    x, ok = dec.residual(ifo), seg.fit_mask()
    n = int(seconds * seg.fs)
    w = np.hanning(n)
    norm = seg.fs * (w ** 2).sum()
    P = [2 * np.abs(np.fft.rfft((x[s:s + n] - x[s:s + n].mean()) * w)) ** 2 / norm
         for s in range(0, seg.n - n + 1, n // 2) if ok[s:s + n].all()]
    return np.fft.rfftfreq(n, 1 / seg.fs), np.mean(P, axis=0)


def run_event(name):
    dec = Decomposition.load(DATA_DIR / "runs" / f"{name}-generic_smart_filters.pkl")
    ev = dec.event
    res = {}
    for ifo, seg in ev.segments.items():
        fs = seg.fs
        tc = ev.gps - seg.t0
        m = seg.fit_mask()
        tt = seg.times[~m]
        hole = (tt.min() - tc, tt.max() + 1 / fs - tc)
        fP, Pm = residual_psd(dec, ifo)
        series = {"residual": dec.residual(ifo), "clean": seg.data - dec.known_noise(ifo), "raw": seg.data}
        wh = {k: whiten_full(v, fs, fP, Pm) for k, v in series.items()}
        fM, PM = mean_psd(dec, ifo)
        wh["residual_meanpsd"] = whiten_full(series["residual"], fs, fM, PM)
        wh["residual_fir4s"] = fir_whiten(series["residual"], fs, fP, Pm)
        # off-source centres: 64 s windows, not overlapping +-64 s of the merger, 16 s from the ends
        cs = np.arange(48.0, seg.duration - 48.0 + 1e-9, 64.0)
        cs = cs[np.abs(cs - tc) >= 64.0]
        r = {"hole": hole, "tc": tc, "off_centres": cs}
        for k, x in wh.items():
            f, starts, P = periodograms(x, fs)
            on, non = window_stats(f, starts, P, fs, tc, hole)
            off = [window_stats(f, starts, P, fs, c, hole)[0] for c in cs]
            r[k] = {"on": on, "n_on": non, "off": off}
            if k == "residual":
                # time profile: 15-100 Hz band mean per 4 s segment (centre time rel. merger), whole hour
                kb = (f >= 15) & (f < 100)
                r["prof_t"] = (starts / fs + SEC / 2) - tc
                r["prof_band"] = P[:, kb].mean(axis=1)
                r["prof_bands"] = {f"{lo}-{hi}": P[:, (f >= lo) & (f < hi)].mean(axis=1) for lo, hi in BANDS}
                r["f"] = f
                n = int(SEC * fs)
                a, b = starts / fs, (starts + n) / fs
                ok = (a >= tc - 32) & (b <= tc + 32) & ((b <= tc + hole[0]) | (a >= tc + hole[1]))
                r["on_spec"] = P[ok].mean(axis=0)
                offspec = []
                for c in cs:
                    okc = (a >= c - 32) & (b <= c + 32) & ((b <= c + hole[0]) | (a >= c + hole[1]))
                    offspec.append(P[okc].mean(axis=0))
                r["off_spec"] = np.array(offspec)
                # 1 s resolution band-passed (15-100 Hz) power +-128 s
                X = np.fft.rfft(x)
                fr = np.fft.rfftfreq(len(x), 1 / fs)
                X[(fr < 15) | (fr >= 100)] = 0
                y = np.fft.irfft(X, len(x))
                i0 = int((tc - 128) * fs)
                yy = y[i0:i0 + int(256 * fs)] ** 2
                r["bp1s"] = yy.reshape(256, -1).mean(axis=1) / (85 / (fs / 2))
                # hour reference for the 1 s band power
                nh = len(y) // int(fs)
                r["bp1s_hour"] = (y[:nh * int(fs)] ** 2).reshape(nh, -1).mean(axis=1) / (85 / (fs / 2))
            del P
        res[ifo] = r
        print(name, ifo, {k: r[k]["on"] for k in ("raw", "clean", "residual")}, flush=True)
    del dec
    return res


if __name__ == "__main__":
    evs = sys.argv[1:] or EVENTS
    for e in evs:
        out = run_event(e)
        with open(f"{OUT}/{e}.pkl", "wb") as fh:
            pickle.dump(out, fh)
