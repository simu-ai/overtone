"""Localise H1-L1 residual correlation around the merger in time x band, vs 2000 background windows."""
import sys, numpy as np
sys.path.insert(0, "/Users/thijs/Projects/overtone/docs/research/xresid/code")
from stft import stft, block_psd
from scipy.signal import butter, sosfiltfilt
S = "/private/tmp/claude-501/s/888114121113/scratchpad/xresid"
d = np.load(f"{S}/res.npz"); fs = float(d["fs"]); n = len(d["res_H1"])
t = np.arange(n) / fs; tc = d["gps"] - d["t0_H1"]
keep = d["mask_H1"] & d["mask_L1"] & (np.abs(t - tc) > 30)

def psd(x):
    ts, ok, X = stft(x, fs, 4, keep); return np.median(np.abs(X[ok]) ** 2, 0) / np.log(2)
def whiten(x, P):
    F = np.fft.rfft(x); fr = np.fft.rfftfreq(len(x), 1 / fs)
    Pi = np.interp(fr, np.fft.rfftfreq(16384, 1 / fs), P)
    return np.fft.irfft(F / np.sqrt(Pi), len(x))

# noise-fit hygiene: a x1000 burst in the protected window must leave the PSD unchanged
xh = 1e21 * d["res_H1"]; P = psd(xh)
xb = xh.copy(); w = (t > tc - 4) & (t < tc + 1); xb[w] += 1000 * np.std(xh) * np.random.default_rng(0).standard_normal(w.sum())
print("burst check: max rel PSD change", np.max(np.abs(psd(xb) / P - 1)))

kinds = {"res": "res", "knr": "knr"}
bands = [(30, 60), (60, 120), (120, 250), (250, 500), (30, 500)]
lag = 41; lags = np.arange(-lag, lag + 1)
def stat(h, l, a, b):
    hh = h[a:b]; best = (0, 0)
    for k in lags:
        ll = l[a + k:b + k]; r = np.dot(hh, ll) / np.sqrt(np.dot(hh, hh) * np.dot(ll, ll))
        if abs(r) > abs(best[0]): best = (r, k / fs * 1e3)
    return best
rng = np.random.default_rng(3)
half = {0.125: None, 0.5: None}
for kind in ("knr", "res"):
    W = {ifo: whiten(1e21 * d[f"{kind}_{ifo}"], psd(1e21 * d[f"{kind}_{ifo}"])) for ifo in ("H1", "L1")}
    for b in bands:
        sos = butter(8, b, "bandpass", fs=fs, output="sos")
        h = sosfiltfilt(sos, W["H1"]); l = sosfiltfilt(sos, W["L1"])
        for hw in (0.125, 0.5):
            m = int(hw * fs)
            cands = np.where(keep)[0]; cands = cands[(cands > 20 * fs) & (cands < n - 20 * fs)]
            bg = np.array([abs(stat(h, l, c - m, c + m)[0]) for c in rng.choice(cands, 600, replace=False)])
            cent = np.arange(tc - 1.0, tc + 0.6, hw / 2)
            rows = []
            for c in cent:
                ci = int(round(c * fs)); r, tau = stat(h, l, ci - m, ci + m)
                p = (1 + (bg >= abs(r)).sum()) / (1 + len(bg)); rows.append((c - tc, r, tau, p))
            best = min(rows, key=lambda x: x[3])
            at0 = min(rows, key=lambda x: abs(x[0]))
            print(f"{kind} {b} win {2*hw:.2f}s: at merger r={at0[1]:+.3f} tau={at0[2]:+.1f}ms p={at0[3]:.3f} | "
                  f"best over {len(rows)} windows: dt={best[0]:+.3f}s r={best[1]:+.3f} tau={best[2]:+.1f}ms p={best[3]:.3f} | bg95={np.quantile(bg,.95):.3f}")
            np.save(f"{S}/merger_{kind}_{b[0]}_{b[1]}_{hw}.npy", np.array(rows))
