"""L1 (and H1) 60 Hz sidebands: spectrum of the carrier-demodulated baseband, per harmonic; frequency stability."""
import numpy as np, pickle
from mh import *
out = {}
for ifo in ["L1", "H1"]:
    trk = track(ifo)
    x, uf = prepare(other(ifo))
    HAR = (1, 2, 3, 4, 5, 6, 7, 9)
    b = Bands(x, uf, trk, HAR, bw=2.0)
    # residual after the current mains template (n=1..3), for n>3 the data itself
    xr, _ = prepare(other(ifo) - tmpl("mains", ifo))
    br = Bands(xr, uf, trk, HAR, bw=2.0)
    T = len(b.t) / 2.0
    for i, n in enumerate(HAR):
        for lab, bb in (("data", b), ("resid", br)):
            y = bb.Z[i] * np.exp(-1j * n * bb.phi)          # demodulated with the tracked phase
            yf = bb.Z[i]                                    # fixed 60n frame
            w = np.where(bb.use, 1.0, 0.0)
            # remove the slowly varying carrier (64 s running mean) so the sidebands stand out
            for frame, yy in (("tracked", y), ("fixed", yf)):
                Y = np.fft.fftshift(np.fft.fft(yy * w)); fr = np.fft.fftshift(np.fft.fftfreq(len(yy), 0.5))
                P = np.abs(Y) ** 2
                out[(ifo, n, lab, frame)] = (fr, P)
        fr, P = out[(ifo, n, "resid", "tracked")]
        fl = np.median(P[(np.abs(fr) > 0.3) & (np.abs(fr) < 0.9)])
        pk = []
        for s in (+1, -1):
            sl = np.abs(fr - s * 0.2103) < 0.01
            pk.append((fr[sl][np.argmax(P[sl])], P[sl].max() / fl))
        fr2, P2 = out[(ifo, n, "resid", "fixed")]; fl2 = np.median(P2[(np.abs(fr2) > 0.3) & (np.abs(fr2) < 0.9)])
        pk2 = [P2[np.abs(fr2 - s * 0.2103) < 0.01].max() / fl2 for s in (1, -1)]
        print(f"{ifo} n={n}: tracked-frame peaks near +-0.2103: {[(round(a,5), round(c,1)) for a,c in pk]}  fixed-frame max: {[round(c,1) for c in pk2]}", flush=True)
pickle.dump(out, open("s4_sb.pkl", "wb"))
