"""Part 1b (+1c PM channel): L1 60 Hz modulation sidebands. Witness regression (low-passed strain, direct or
in-painted across the protected window), stochastic AM (OU + damped oscillator Kalman, ML), and the joint model.
Scores: sideband excess (0.12-0.30 Hz) of the AM channel removed out of fold (witness: 8 contiguous folds;
stochastic: leave-one-out smoother prediction), and the in-gap excess removed in 8 s held-out gaps every 64 s
(hyperparameters and coefficients fitted without the gaps)."""
import json
import pickle
import sys

import numpy as np
from scipy.signal import welch, butter, sosfiltfilt

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mainsfit import *  # noqa
import envelope as env

DT = 0.5
LAGS = np.arange(-12, 13, 2)            # +-6 s at 1 s spacing, in 2 Hz samples


def block_decimate(x, m):
    n = len(x) // m
    return x[: n * m].reshape(n, m).mean(1)


def lowpass_witness(x, inpaint, t_grid, ctx=60.0, guard=4.0):
    """Strain band-passed to 0.04-0.45 Hz on the tracker grid (2 Hz), unit rms. Decimation to 8 Hz by a zero-phase
    FIR chain (the strain is high-passed at the source: its 8-16 Hz content is 100x the 0.2 Hz content, so a block
    mean would alias it). inpaint=True: the strain's protected samples are zeroed with the 0.5 s fade first, then
    the 8 Hz samples within ``guard`` s of the faded stretch (where the FIR chain spreads the fade) are replaced by
    kriging (GP conditional mean, empirical autocovariance) from +-ctx s around: the witness never reads a
    protected sample."""
    from scipy.signal import decimate
    from overtone.dsp import fade_gaps
    if inpaint:
        t = np.arange(len(x)) / FS
        x, _ = fade_gaps(x, ~((t >= PROT[0]) & (t < PROT[1])), FS, 0.5)
    x8 = decimate(decimate(decimate(x, 8, ftype="fir"), 8, ftype="fir"), 8, ftype="fir")
    t8 = np.arange(len(x8)) / 8
    if inpaint:
        bad = (t8 > PROT[0] - 0.5 - guard) & (t8 < PROT[1] + 0.5 + guard)
        ctxm = (~bad) & (np.abs(t8 - TC) < ctx + guard + 3)
        xg = np.where(bad, 0, x8)
        L = int((2 * ctx + 2 * guard + 20) * 8)
        F = np.fft.rfft(xg - xg[~bad].mean(), 2 * len(xg))
        acf = np.fft.irfft(np.abs(F) ** 2)[:L] / np.sum(~bad)
        io, ib = np.flatnonzero(ctxm), np.flatnonzero(bad)
        C = lambda a, b: acf[np.abs(a[:, None] - b[None, :])]
        Koo = C(io, io) + 1e-6 * acf[0] * np.eye(len(io))
        mu = xg[~bad].mean()
        x8 = x8.copy()
        x8[ib] = mu + C(ib, io) @ np.linalg.solve(Koo, x8[io] - mu)
    sos = butter(4, [0.04, 0.45], btype="band", fs=8.0, output="sos")
    w8 = sosfiltfilt(sos, x8)
    w = np.interp(t_grid, t8, w8)
    inner = (t_grid > 64) & (t_grid < t_grid[-1] - 64)
    w[~inner] = 0.0                          # decimation / filtfilt end transients
    return w / np.std(w[inner])


def excess(r, use, floor=None, lo=0.12, hi=0.30):
    """One-sided Welch of the channel (unusable samples zeroed; nperseg 512 at 2 Hz); excess Hz-eq in lo-hi."""
    g = np.flatnonzero(use)
    seg = slice(g[0], g[-1])
    nu, S = welch(np.where(use, r, 0)[seg], fs=2.0, nperseg=512)
    if floor is None:
        floor = np.median(S[(nu > 0.45) & (nu < 0.95)])
    k = (nu >= lo) & (nu < hi)
    return np.sum(S[k] / floor - 1) * (nu[1] - nu[0]), floor, nu, S / floor


def gap_excess(r, pred, gapd, Rh):
    """In-gap mean power above the noise (Rh = per-sample noise variance of the channel), before and after."""
    b = np.mean(r[gapd] ** 2) - Rh
    a = np.mean((r[gapd] - pred[gapd]) ** 2) - Rh
    return b, a


def main(ifo="L1", n=1, witness=True):
    st = pickle.load(open(SCR + f"cache/mains_fix_{ifo}.pkl", "rb"))
    x = partial(ifo)
    comp = mm.MainsComponent()
    xx, _ = comp._prepare(segment(ifo, x))
    t, u, H, a, use, R = env.carrier_frame(st, xx, FS, n)
    sc = np.sqrt(R / 2)                       # noise units: each real channel has unit noise variance
    rA, rP, H, R = (u.real - H) / sc, u.imag / sc, H / sc, 2.0
    nt = len(t)
    gaps = gap_mask(len(x))
    gapd = np.zeros(nt, bool)
    idx = np.clip((t * FS).astype(int), 0, len(x) - 1)
    gapd = gaps[idx] & use
    use_g = use & ~(np.convolve(gapd, np.ones(3), "same") > 0)     # gaps (+1 sample guard) held out
    folds = (np.arange(nt) * 8 // nt)
    out = {}
    eA0, fA, nu, SA0 = excess(rA, use, 1.0)
    eP0, fP, _, SP0 = excess(rP, use, 1.0)
    eA0s, *_ = excess(rA, use, fA, 0.003, 0.06)
    eP0s, *_ = excess(rP, use, fP, 0.003, 0.06)
    print(f"{ifo} {60 * n} Hz: AM sideband excess {eA0:.3f}, slow {eA0s:.3f}; PM sideband {eP0:.3f}, slow {eP0s:.3f} "
          f"Hz-eq; kappa_floor AM {fA / (R / 2):.2f}", flush=True)
    spectra = {"nu": nu, "AM0": SA0, "PM0": SP0}
    Rh = 1.0
    from scipy.signal import coherence
    g = np.flatnonzero(use); sl = slice(g[0], g[-1])
    # ---- witness
    if not witness:
        return chans(ifo, n, t, rA, rP, H, R, use, use_g, gapd, Rh, eA0, eP0, fA, fP, spectra, None, None, {})
    wD = lowpass_witness(x, False, t)
    wI = lowpass_witness(x, True, t)
    win = (t > PROT[0] - 1) & (t < PROT[1] + 1)
    print(f"   witness in the window: rms(direct - inpainted)/rms(witness) = {np.std((wD - wI)[win]):.3f}; "
          f"outside +-60 s identical to {np.max(np.abs(wD - wI)[np.abs(t - TC) > 60]):.1e}", flush=True)
    for name, w in (("direct", wD), ("inpaint", wI)):
        nuc, C = coherence(np.where(use, rA, 0)[sl], (H * w)[sl], fs=2.0, nperseg=512)
        k = (nuc > 0.15) & (nuc < 0.28)
        print(f"   coherence(AM, |a| w_{name}) 0.15-0.28 Hz: mean {C[k].mean():.3f} max {C[k].max():.3f} (null ~{512 / len(g):.3f})")
    res = {}
    for name, w in (("direct", wD), ("inpaint", wI)):
        X = env.witness_design(w, H, LAGS)
        pw, c = env.witness_oof(rA, X, use, folds)
        e1, *_ = excess(rA - pw, use, fA)
        e1s, *_ = excess(rA - pw, use, fA, 0.003, 0.06)
        pg, _ = env.witness_oof(rA, X, use_g, folds)
        gb, ga = gap_excess(rA, pg, gapd, Rh)
        res[name] = dict(oof_sb=e1, oof_slow=e1s, gap=(gb, ga), pred=pw, coef=c)
        print(f"   witness ({name}): AM sideband excess out of fold {eA0:.3f} -> {e1:.3f} "
              f"({100 * (1 - e1 / eA0):.0f} %); gap in-gap excess {gb:.3f} -> {ga:.3f} ({100 * (1 - ga / gb):.0f} %)",
              flush=True)
    # null: shifted witness
    for sh in (600, 1400, 2200, 3000):
        w = np.roll(wI, sh)
        X = env.witness_design(w, H, LAGS)
        pw, _ = env.witness_oof(rA, X, use, folds)
        e1, *_ = excess(rA - pw, use, fA)
        print(f"   null witness shifted {sh / 2:.0f} s: {eA0:.3f} -> {e1:.3f} ({100 * (1 - e1 / eA0):.0f} %)", flush=True)
    # ---- stochastic AM / PM channels, and the joint model
    pw = res["inpaint"]["pred"]
    Xw = env.witness_design(wI, H, LAGS)
    pwg, _ = env.witness_oof(rA, Xw, use_g, folds)
    return chans(ifo, n, t, rA, rP, H, R, use, use_g, gapd, Rh, eA0, eP0, fA, fP, spectra, pw, pwg, res)


def chans(ifo, n, t, rA, rP, H, R, use, use_g, gapd, Rh, eA0, eP0, fA, fP, spectra, pw, pwg, res):
    todo = [("AM", rA, fA, eA0, rA), ("PM", rP, fP, eP0, rP)]
    if pw is not None:
        todo.insert(1, ("AM+witness", rA - pw, fA, eA0, rA))
        np.save(SCR + f"cache/env_{ifo}_{n}_witness.npy", dict(pw=pw, pwg=pwg))
    for chan, r, fl, e0, rin in todo:
        p, ll, ll0 = env.fit_channel(r, H, R, use, DT)
        ll1, pred, loo = env.run_channel(r, H, R, use, DT, p)
        e1, *_ = excess(r - loo, use, fl)
        es0, *_ = excess(rin, use, fl, 0.003, 0.06)
        es1, *_ = excess(r - loo, use, fl, 0.003, 0.06)
        ei, *_ = excess(r - pred, use, fl)
        # held-out gaps: hyperparameters refitted without the gaps
        rg = r if chan != "AM+witness" else rA - pwg
        pg_, *_ = env.fit_channel(rg, H, R, use_g, DT, p0=p)
        _, predg, _ = env.run_channel(rg, H, R, use_g, DT, pg_, loo=False)
        if chan == "AM+witness":
            gb, ga = gap_excess(rA, pwg + predg, gapd, Rh)
        else:
            gb, ga = gap_excess(r, predg, gapd, Rh)
        rv = r[use]
        loo_r2 = (np.mean(rv ** 2) - np.mean((rv - loo[use]) ** 2)) / (np.mean(rv ** 2) - p["kappa"])
        print(f"   {chan}: LOO fraction of the excess variance predicted {100 * loo_r2:.0f} % "
              f"(excess variance {np.mean(rv ** 2) - p['kappa']:.3f} noise units)")
        res[chan] = dict(p=p, dLL=ll - ll0, loo_sb=e1, gap=(gb, ga), loo_r2=loo_r2)
        print(f"   {chan}: ML {({k: round(v, 4) for k, v in p.items()})}, dLL vs noise {ll - ll0:.1f}; sideband "
              f"excess {e0:.3f} -> LOO {e1:.3f} ({100 * (1 - e1 / e0):.0f} %), in-sample {ei:.3f}; slow {es0:.3f} -> "
              f"LOO {es1:.3f}; gaps {gb:.3f} -> {ga:.3f} ({100 * (1 - ga / gb):.0f} %)", flush=True)
        spectra[chan] = excess(r - loo, use, fl)[3]
        np.save(SCR + f"cache/env_{ifo}_{n}_{chan}.npy", dict(p=p, pred=pred, loo=loo))
    np.save(SCR + f"cache/b1_{ifo}_{n}.npy", dict(spectra=spectra, res={k: {kk: vv for kk, vv in v.items()
                                                                          if kk not in ("pred",)} for k, v in res.items()}),
            allow_pickle=True)


if __name__ == "__main__":
    for spec in sys.argv[1:] or ["L1:1"]:
        ifo, n, *w = spec.split(":")
        main(ifo, int(n), witness=not w)
