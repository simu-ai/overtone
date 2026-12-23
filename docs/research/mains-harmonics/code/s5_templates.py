"""Template-only extension: harmonics n>=4 with the tracked phase, CV-chosen coupling basis, joint fit with a
fixed-frequency nuisance sinusoid at 60n Hz (Legendre-0), which is NOT part of the mains template.
Saves full-rate templates and per-harmonic diagnostics."""
import numpy as np, pickle, time
from scipy.stats import chi2
from mh import *
CV = pickle.load(open("s2_cv.pkl", "rb"))
SIG = pickle.load(open("s3_sig.pkl", "rb"))
BASIS = {"const": (0, None), "leg2": (2, None), "ks1920": (0, 1920.), "ks960": (0, 960.), "ks512": (0, 512.),
         "ks256": (0, 256.), "ks128": (0, 128.), "ks64": (0, 64.)}
ALPHA = 0.01 / 40
SKIP = {"L1": {17}}          # violin 2nd-harmonic forest inside the band
out = {}
for ifo in ["H1", "L1"]:
    t0 = time.time()
    trk = track(ifo); x, uf = prepare(other(ifo))
    HAR = tuple(range(1, 21))
    b = Bands(x, uf, trk, HAR, bw=2.0)
    info, T_new, T_nuis, T_123cv = {}, np.zeros(N), np.zeros(N), np.zeros(N)
    for i, n in enumerate(HAR):
        s = SIG[ifo][n - 1]
        real = min(s["p_chi20"], s["p_chi22"]) < ALPHA and max(s["obs0"] - s["null_max0"], s["obs2"] - s["null_max2"]) > 0 and n not in SKIP.get(ifo, ())
        name = max([k for k in BASIS], key=lambda k: CV[ifo][n]["row"][k]["tracked"])
        order, ks = BASIS[name]
        B = coupling_basis(b.t, b.span, order, ks)
        u = b.use; z = b.Z[i]
        E = np.exp(1j * n * b.phi)
        # joint LS in the band frame: z = (B c) e^{i n phi} + d (fixed sinusoid at exactly 60n Hz)
        A = np.c_[B * E[:, None], np.ones(len(z))]
        sol, *_ = np.linalg.lstsq(A[u], z[u], rcond=None)
        c, d = sol[:-1], sol[-1]
        c_alone, *_ = np.linalg.lstsq((B * E[:, None])[u], z[u], rcond=None)
        R = b.R[i]
        d_chi2 = np.abs(d) ** 2 * u.sum() / (R / 2)          # approx (const fixed term)
        overlap = np.abs(np.mean(E[u]))                        # |<e^{i n phi}>|: tracked vs fixed overlap
        info[n] = dict(real=real, basis=name, nk=B.shape[1], coeffs=c, fixed_amp=np.abs(d), fixed_dchi2=d_chi2,
                       overlap=overlap, amp=np.sqrt(np.mean(np.abs(B[u] @ c) ** 2)), R=R,
                       snr=np.mean(np.abs(B[u] @ c) ** 2) / R,
                       shift_by_nuis=np.linalg.norm(B[u] @ (c - c_alone)) / max(1e-30, np.linalg.norm(B[u] @ c)))
        print(f"{ifo} n={n:2d} real={real!s:5} basis {name:6s} SNR/sample {info[n]['snr']:9.3g}  fixed-60n |d|^2 dchi2 {d_chi2:7.1f}  overlap {overlap:.3f}  rel change from nuisance {info[n]['shift_by_nuis']:.3f}", flush=True)
        if n >= 4 and real:
            T_new += full_template(trk, n, c, b.span, ks, order=order)
            T_nuis += np.real(d * np.exp(2j * np.pi * 60 * n * np.arange(N) / FS))
        if n <= 3:
            T_123cv += full_template(trk, n, c_alone, b.span, ks, order=order)
    np.save(f"T_new_{ifo}.npy", T_new); np.save(f"T_nuis_{ifo}.npy", T_nuis); np.save(f"T_123cv_{ifo}.npy", T_123cv)
    out[ifo] = info
    print(ifo, "time", time.time() - t0)
pickle.dump(out, open("s5_info.pkl", "wb"))
