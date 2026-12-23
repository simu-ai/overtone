"""Line residues: demodulate the residual at each line (1 Hz band, 1 Hz rate). Envelope spectrum, episodes,
AM vs PM w.r.t. the model, and a random-walk complex amplitude (local-level Kalman, q by ML) with a held-out
gap score."""
import sys, pickle
import numpy as np
from scipy.signal import welch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from linebb import baseband1, noise_norm, kalman_ll

st = pickle.load(open(SCR + "cache/states.pkl", "rb"))
LINES = {
    "H1": [(60, "mains", 1), (120, "mains", 2), (180, "mains", 3), (35.9, "calibration", 0), (36.7, "calibration", 0),
           (37.3, "calibration", 0), (331.9, "calibration", 0), (1083.7, "calibration", 0),
           (40.94, None, 0), (59.508, None, 0), (179.23, None, 0), (28.22, None, 0)],
    "L1": [(60, "mains", 1), (120, "mains", 2), (180, "mains", 3), (34.7, "calibration", 0), (35.3, "calibration", 0),
           (33.7, "calibration", 0), (331.3, "calibration", 0), (1083.1, "calibration", 0),
           (59.79, None, 0), (60.215, None, 0), (27.89, None, 0)],
}
QS = np.logspace(-7, -0.5, 27)


def main():
    rows = []
    for ifo, lines in LINES.items():
        tr = st["mains"][ifo]
        for f0, comp, n in lines:
            t, y = baseband1(ifo, "res", f0)
            nn = noise_norm(ifo, f0)
            y = y / nn
            ym = None
            if comp is not None:
                _, ym = baseband1(ifo, comp, f0); ym = ym / nn
            if n:
                ph = np.exp(-1j * n * tr.phase_at(t))
                y = y * ph
                ym = ym * ph
            good = (np.abs(t - TC) > 30) & (t > 8) & (t < t[-1] - 8)
            # envelope spectrum (two-sided), excess split
            nu, S = welch(y[good[: len(y)]], fs=1.0, nperseg=256, return_onesided=False, detrend=False)
            off = (np.abs(nu) > 0.35)
            Sn = np.median(S[off])
            S = S / Sn
            dnu = nu[1] - nu[0]
            ex_c = np.sum(S[np.abs(nu) <= 0.06] - 1) * dnu
            ex_sb = np.sum(S[(np.abs(nu) > 0.12) & (np.abs(nu) < 0.3)] - 1) * dnu
            yg = y.copy(); R = np.mean(np.abs(y[good]) ** 2)  # includes residue
            Rn = Sn                                          # noise per sample (welch density * fs=1)
            excess = np.mean(np.abs(y[good]) ** 2) - Rn
            # episodes: 16 s blocks
            nb = len(y) // 16
            blk = (np.abs(y[: nb * 16]) ** 2).reshape(nb, 16).mean(1) - Rn
            gb = good[: nb * 16].reshape(nb, 16).all(1)
            pos = np.clip(blk[gb], 0, None)
            top5 = np.sort(pos)[::-1][:5].sum() / max(pos.sum(), 1e-12)
            # AM vs PM w.r.t. the model
            am = pm = np.nan
            if ym is not None and np.median(np.abs(ym)) > 0:
                u = y * np.conj(ym) / np.maximum(np.abs(ym), 1e-30)
                ub = u[: nb * 16].reshape(nb, 16).mean(1)[gb]
                am = (np.var(ub.real) - Rn / 32) * 16          # excess power per sample, Hz-eq-ish
                pm = (np.var(ub.imag) - Rn / 32) * 16
                mod_amp = np.median(np.abs(ym))
            else:
                mod_amp = 0.0
            # random-walk complex amplitude, q by ML (R fixed to the off-line noise)
            miss = ~good
            lls = np.array([kalman_ll(y, q, R=Rn, miss=miss)[0] for q in QS])
            ll0 = kalman_ll(y, 1e-12, R=Rn, miss=miss)[0]
            qml = QS[np.argmax(lls)]
            # held-out gaps: 8 s of every 64 s
            gap = np.zeros(len(y), bool)
            for s0 in np.arange(20, len(y) - 30, 64):
                gap[s0:s0 + 8] = True
            gap &= good
            _, sm, Ps = kalman_ll(y, qml, R=Rn, miss=miss | gap)
            before = np.mean(np.abs(y[gap]) ** 2) - Rn
            after = np.mean(np.abs(y[gap] - sm[gap]) ** 2) - Rn
            r = dict(ifo=ifo, f0=f0, model=comp or "-", excess=excess, ex_carrier=ex_c, ex_sidebands=ex_sb,
                     top5blocks=top5, AM=am, PM=pm, model_amp=mod_amp, q_ml=qml, dLL=lls.max() - ll0,
                     gap_before=before, gap_after=after)
            rows.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            np.savez(SCR + f"cache/bb_{ifo}_{f0}.npz", t=t, y=y, ym=ym if ym is not None else 0, nu=nu, S=S, lls=lls,
                     QS=QS, blk=blk, gb=gb)
    import pandas as pd
    pd.DataFrame(rows).to_csv(SCR + "cache/s4_lines.csv", index=False)


if __name__ == "__main__":
    main()
