"""(3) Inject a (2,2,0) damped sinusoid (SNR 8 in H1) and refit f, tau, amplitude with the start time fixed,
on three versions of the data:  c = raw - signal (no line model), a = all line models except resonance
(violins left in), b = all models incl. resonance. Each version has its own PSD (4 s median Welch over the hour),
as an analysis would. N injection times across the hour (merger +-20 s excluded). Noise-free bias check too."""
import sys, numpy as np
from scipy.signal import welch
from scipy.signal.windows import tukey
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r1_fraction import QN, SCR
F0, TAU0 = QN[0]
SNR = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
IFO = sys.argv[1] if len(sys.argv) > 1 else "H1"
FS = 4096.0; L = 8.0; NL = int(L * FS); OFF = 4.0          # chunk of 8 s, ringdown starts at 4 s
t = np.arange(NL) / FS; tr = t - OFF; on = tr >= 0
WIN = tukey(NL, 0.1)
fr = np.fft.rfftfreq(NL, 1 / FS); df = fr[1]; K = (fr >= 20) & (fr <= 1000)

def basis(f, tau):
    e = np.where(on, np.exp(-np.clip(tr, 0, None) / tau), 0.0)
    return np.fft.rfft(WIN * e * np.cos(2 * np.pi * f * tr))[K] / FS, np.fft.rfft(WIN * e * np.sin(2 * np.pi * f * tr))[K] / FS

def ip(A, B, S):
    return 4 * np.real(np.sum(A * np.conj(B) / S)) * df

def profile(D, S, f, tau):
    b1, b2 = basis(f, tau)
    G = np.array([[ip(b1, b1, S), ip(b1, b2, S)], [ip(b2, b1, S), ip(b2, b2, S)]])
    v = np.array([ip(D, b1, S), ip(D, b2, S)])
    c = np.linalg.lstsq(G, v, rcond=1e-12)[0]
    return 0.5 * v @ c, c                               # max log-likelihood over the linear amplitudes

def fit(D, S):
    obj = lambda p: -profile(D, S, p[0], np.exp(p[1]))[0]
    r = minimize(obj, [F0, np.log(TAU0)], method="Nelder-Mead", bounds=[(150, 400), (np.log(5e-4), np.log(0.03))], options=dict(xatol=1e-3, fatol=1e-4))
    _, c = profile(D, S, r.x[0], np.exp(r.x[1]))
    return r.x[0], np.exp(r.x[1]) * 1e3, np.hypot(*c)

if __name__ == "__main__":
    z = np.load(SCR + f"arr_{IFO}.npz")
    noise_models = ["response", "mains", "calibration", "comb"]
    base = z["raw"] - z["signal"]
    var = {"c_noline": base}
    var["a_noviolin"] = base - sum(z[c] for c in noise_models)
    var["b_all"] = var["a_noviolin"] - z["resonance"]
    n = len(base); tm = n / FS / 2 - 0.0   # (merger at 2566.43 s)
    PS = {}
    for k, x in var.items():
        f, P = welch(x, fs=FS, nperseg=int(4 * FS), average="median")
        PS[k] = np.interp(fr[K], f, P)
    var["a_psdb"] = var["a_noviolin"]; PS["a_psdb"] = PS["b_all"]      # violins in the data, b's PSD
    # amplitude for SNR in variant b
    b1, _ = basis(F0, TAU0); A0 = SNR / np.sqrt(ip(b1, b1, PS["b_all"]))
    inj = A0 * np.where(on, np.exp(-np.clip(tr, 0, None) / TAU0), 0) * np.cos(2 * np.pi * F0 * tr)
    Hinj = np.fft.rfft(WIN * inj)[K] / FS
    print(IFO, "SNR per variant PSD:", {k: round(float(np.sqrt(ip(Hinj, Hinj, S))), 3) for k, S in PS.items()})
    print("noise-free fit (b PSD):", fit(Hinj, PS["b_all"]), "true", F0, TAU0 * 1e3, A0)
    rng = np.random.default_rng(1)
    starts = np.arange(64, 3840 - 64, 37.3)
    starts = starts[np.abs(starts - 2566.43) > 20]
    rows = []
    for s in starts:
        i0 = int((s - OFF) * FS)
        r = []
        for k, x in var.items():
            D = np.fft.rfft(WIN * (x[i0:i0 + NL]))[K] / FS + Hinj
            r.append(fit(D, PS[k]))
        rows.append(np.array(r).ravel())
    R = np.array(rows)
    np.save(SCR + f"inj_{IFO}_{SNR:g}.npy", R)
    names = list(var)
    print(f"N = {len(R)} injections; true f {F0:.2f} Hz, tau {TAU0*1e3:.3f} ms, A 1")
    for j, k in enumerate(names):
        fh, th, ah = R[:, 3 * j], R[:, 3 * j + 1], R[:, 3 * j + 2] / A0
        print(f" {k:11s} f {np.mean(fh)-F0:+6.2f} +- {np.std(fh):5.2f} Hz (se {np.std(fh)/np.sqrt(len(R)):.2f}) | "
              f"tau {np.median(th)-TAU0*1e3:+6.3f} (median) sd {np.std(th):.3f} ms | A {np.mean(ah)-1:+.3f} +- {np.std(ah):.3f}")
    for j, k in ((0, "c-b"), (1, "a-b"), (3, "a(PSD b)-b")):
        for q, lab, sc in ((0, "f", 1), (1, "tau", 1), (2, "A", 1 / A0)):
            d = (R[:, 3 * j + q] - R[:, 6 + q]) * sc
            ref = np.std(R[:, 6 + q] * sc)
            print(f"  paired {k} {lab:3s}: mean {np.mean(d):+.4f}, sd {np.std(d):.4f}, max|d| {np.max(np.abs(d)):.4f}; "
                  f"in units of the statistical sd: mean {np.mean(d)/ref:+.3f}, sd {np.std(d)/ref:.3f}")
