"""Size the one asymmetry of the injection null: the noise models were fitted on the off-source data (where the
injections go) but never saw the protected window. If the fits absorb noise, the off-source residual has less power
in the template's band than the on-source residual.

Measure: the matched-filter output of the (gated) residual with the run's own template, c(tau) = <r, h(. - tau)> /
|h| (complex: the template and its quadrature), so E|c|^2 = 2 for noise of the whitening PSD. On-source: lags 0.05 <=
|tau| <= 0.5 s (the shifted template stays >= 96 % inside the protected window; the merger itself is left out).
Off-source: every lag within +-256 s whose shifted template is clear of the protected window and of the gates.
Ratio R = mean |c|^2 on / mean |c|^2 off per detector; R > 1 means the on-source residual is noisier than where the
noise models fitted. Writes docs/research/combine/asymmetry.json.

uv run python docs/research/combine/code/asymmetry.py [--workers 4]"""
import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
sys.path.insert(0, __file__.rsplit("/", 1)[0])

import numpy as np

import runs
from masks import window_from

OUT = Path(os.environ.get("COMBINE_OUT", Path(__file__).resolve().parents[1])) / "asymmetry.json"


def one(name):
    from scipy.signal import hilbert
    from overtone.pipeline import whiten_full
    r = runs.load(name)
    mask = json.loads((runs.RUNS / f"{name}-lvk_mask.json").read_text())
    out = {}
    for ifo, seg in r.event.segments.items():
        f, P = r.psd(ifo)
        P = P.copy()
        P[f < 20.0] = np.inf                                       # the leftover band (f_lower 20 Hz)
        t = seg.t0 + seg.times - r.gps
        w = window_from(mask, ifo, t)
        rw = whiten_full(r.residual(ifo) * w, seg.fs, f, P)
        hw = whiten_full(r.signal(ifo), seg.fs, f, P)
        sup = np.flatnonzero(r.signal(ifo))
        s0, s1 = sup[0], sup[-1] + 1
        h = hilbert(hw[s0 - 8192:s1 + 8192])                        # analytic whitened template on its support
        h /= np.sqrt(np.sum(np.abs(h) ** 2) / 2)                    # |c|^2 has mean 2 in unit white noise
        n = seg.n
        # c(tau) for all tau: correlation of rw with h placed at its own position
        H = np.zeros(n, dtype=complex)
        H[s0 - 8192:s1 + 8192] = h
        c = np.fft.ifft(np.fft.fft(rw) * np.conj(np.fft.fft(H)))      # c[k] = sum_t rw[t + k] conj(h[t])
        lag = np.arange(n)
        lag = np.where(lag > n // 2, lag - n, lag) / seg.fs
        a2 = np.abs(c) ** 2
        p0, p1 = r.protect
        on = (np.abs(lag) >= 0.05) & (np.abs(lag) <= 0.5)
        gated = np.r_[0, np.cumsum(w < 1)]
        fs = seg.fs
        lo = (s0 / fs) + lag                                         # shifted support start (s from t0)
        hi = (s1 / fs) + lag
        tg0 = r.gps - seg.t0
        clear = ((hi + 1 < tg0 + p0) | (lo - 1 > tg0 + p1)) & (np.abs(lag) <= 256) & (lo > 8) & (hi < seg.duration - 8)
        idx0 = np.clip((lo * fs).astype(int), 0, n)
        idx1 = np.clip((hi * fs).astype(int), 0, n)
        clear &= (gated[idx1] - gated[idx0]) == 0
        # scatter of the same mean over off-source blocks as long as the on-source lag range (2 x 0.45 s)
        nb = int(0.9 * fs)
        k = np.flatnonzero(clear)
        blocks = [a2[k[j:j + nb]].mean() for j in range(0, len(k) - nb, nb) if k[j + nb - 1] - k[j] == nb - 1]
        off = float(a2[clear].mean())
        out[ifo] = {"on_mean": float(a2[on].mean()), "off_mean": off, "n_off": int(clear.sum()),
                    "R": float(a2[on].mean() / off), "R_err": float(np.std(blocks) / off), "n_blocks": len(blocks)}
    return name, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, o in ex.map(one, runs.all_events()):
            res[name] = o
            print(name, {i: round(v["R"], 3) for i, v in o.items()}, flush=True)
    OUT.write_text(json.dumps(res, indent=1))
