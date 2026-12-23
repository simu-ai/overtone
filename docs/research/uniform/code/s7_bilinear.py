"""Bilinear witness test: is the L1 60 Hz modulation (sidebands at +-0.21 Hz) predicted by the low-frequency strain
(0.05-0.5 Hz, the microseism band) itself? Linear FIR regression of the complex residual envelope (carrier frame)
on |a| * s(t - tau), blocked 8-fold CV, scored by the held-out sideband excess."""
import sys, pickle
import numpy as np
from scipy.signal import welch, decimate, butter, sosfiltfilt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from linebb import baseband1, noise_norm

st = pickle.load(open(SCR + "cache/states.pkl", "rb"))


def lowstrain(ifo):
    raw = load(ifo, "raw")
    xd = decimate(decimate(decimate(raw, 8, ftype="fir"), 8, ftype="fir"), 8, ftype="fir")   # 8 Hz
    xd = decimate(xd, 8, ftype="fir")                                                          # 1 Hz
    sos = butter(4, [0.04, 0.45], btype="band", fs=1.0, output="sos")
    s = sosfiltfilt(sos, xd)
    return s / np.std(s)


def run(ifo, f0=60.0, n=1, taps=range(-6, 7), feats="lin"):
    tr = st["mains"][ifo]
    t, yr = baseband1(ifo, "res", f0)
    _, ym = baseband1(ifo, "mains", f0)
    ph = np.exp(-1j * n * tr.phase_at(t)); yr *= ph; ym *= ph
    nn = noise_norm(ifo, f0)
    y = yr * np.conj(ym) / np.abs(ym) / nn            # carrier frame, noise units
    A = np.abs(ym) / nn
    s = lowstrain(ifo)[: len(y)]
    cols = []
    for tau in taps:
        sh = np.roll(s, tau)
        cols.append(A * sh)
        if feats == "quad":
            cols.append(A * (sh ** 2 - 1))
    X = np.array(cols).T.astype(complex)
    good = (np.abs(t - TC) > 30) & (t > 64) & (t < t[-1] - 64)
    nf = 8
    fold = (np.arange(len(y)) * nf // len(y))
    pred = np.zeros(len(y), complex)
    for k in range(nf):
        tr_ = good & (fold != k)
        # complex coefficients: least squares with real X, complex target
        c, *_ = np.linalg.lstsq(X[tr_].real, y[tr_], rcond=None)
        pred[fold == k] = X[fold == k].real @ c
    e = y - pred
    seg = slice(np.flatnonzero(good)[0], np.flatnonzero(good)[-1])
    def env(z):
        nu, S = welch(np.where(good, z, 0)[seg], fs=1, nperseg=256, return_onesided=False, detrend=False)
        return nu, S
    nu, S0 = env(y); _, S1 = env(e)
    off = np.abs(nu) > 0.35
    Sn = np.median(S0[off]); dnu = nu[1] - nu[0]
    sb = (np.abs(nu) > 0.12) & (np.abs(nu) < 0.3)
    b, a_ = np.sum(S0[sb] / Sn - 1) * dnu, np.sum(S1[sb] / Sn - 1) * dnu
    tot0 = np.sum(S0[np.abs(nu) < 0.35] / Sn - 1) * dnu; tot1 = np.sum(S1[np.abs(nu) < 0.35] / Sn - 1) * dnu
    # null: time-reversed witness (keeps its spectrum, breaks the time relation)
    return b, a_, tot0, tot1, (nu, S0 / Sn, S1 / Sn)


if __name__ == "__main__":
    out = {}
    for ifo in ("L1", "H1"):
        for feats in ("lin", "quad"):
            b, a_, t0, t1, spec = run(ifo, feats=feats)
            print(f"{ifo} 60 Hz {feats}: sideband excess (Hz-eq) {b:.3f} -> {a_:.3f} held-out ({100*(1-a_/b) if b>0 else 0:.0f} %); "
                  f"all |nu|<0.35: {t0:.3f} -> {t1:.3f}")
            out[(ifo, feats)] = spec
    # null: circularly shift the witness (edge transients zeroed first) by several lags
    orig = lowstrain
    for sh in (300, 700, 1100, 1500, 1900):
        def shifted(ifo, sh=sh):
            w = orig(ifo).copy(); w[:64] = 0; w[-64:] = 0
            return np.roll(w, sh)
        globals()["lowstrain"] = shifted
        b, a_, t0, t1, _ = run("L1")
        print(f"L1 null (witness shifted {sh} s): sideband {b:.3f} -> {a_:.3f} ({100*(1-a_/b):.0f} %)")
    np.save(SCR + "cache/s7.npy", out, allow_pickle=True)
