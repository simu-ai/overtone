"""Look-elsewhere for the merger scan: same scan (5 bands x 26 windows of 0.25 s) at 80 fake merger times."""
import sys, numpy as np
sys.path.insert(0, "/Users/thijs/Projects/overtone/docs/research/xresid/code")
from stft import stft
from scipy.signal import butter, sosfiltfilt
S = "/private/tmp/claude-501/s/888114121113/scratchpad/xresid"
d = np.load(f"{S}/res.npz"); fs = float(d["fs"]); n = len(d["res_H1"])
t = np.arange(n) / fs; tc = d["gps"] - d["t0_H1"]
keep = d["mask_H1"] & d["mask_L1"] & (np.abs(t - tc) > 30)
def psd(x):
    ts, ok, X = stft(x, fs, 4, keep); return np.median(np.abs(X[ok]) ** 2, 0) / np.log(2)
def whiten(x, P):
    F = np.fft.rfft(x); fr = np.fft.rfftfreq(len(x), 1 / fs)
    return np.fft.irfft(F / np.sqrt(np.interp(fr, np.fft.rfftfreq(16384, 1 / fs), P)), len(x))
W = {i: whiten(1e21 * d[f"res_{i}"], psd(1e21 * d[f"res_{i}"])) for i in ("H1", "L1")}
bands = [(30, 60), (60, 120), (120, 250), (250, 500), (30, 500)]
lags = np.arange(-41, 42); m = int(0.125 * fs)
def rl(h, l, a, b):
    hh = h[a:b]; L = np.stack([l[a + k:b + k] for k in lags])
    return (L @ hh) / np.sqrt(hh @ hh * np.einsum("ij,ij->i", L, L))
rng = np.random.default_rng(11)
cands = np.where(keep)[0]; cands = cands[(cands > 40 * fs) & (cands < n - 40 * fs)]
fakes = rng.choice(cands, 80, replace=False) / fs
minp = {"real": 1.0}; fp = []
F = {}
for b in bands:
    sos = butter(8, b, "bandpass", fs=fs, output="sos"); F[b] = (sosfiltfilt(sos, W["H1"]), sosfiltfilt(sos, W["L1"]))
BG = {b: np.array([np.abs(rl(*F[b], c - m, c + m)).max() for c in rng.choice(cands, 600, replace=False)]) for b in bands}
def scan(center):
    best = 1.0
    for b in bands:
        for c in np.arange(center - 1.0, center + 0.6, 0.0625):
            ci = int(round(c * fs)); s = np.abs(rl(*F[b], ci - m, ci + m)).max()
            best = min(best, (1 + (BG[b] >= s).sum()) / 601)
    return best
real = scan(tc); fake = np.array([scan(c) for c in fakes])
print(f"real min p over scan = {real:.4f}; fake-merger min p: median {np.median(fake):.4f}, "
      f"fraction <= real: {(fake <= real).mean():.2f}")
# 250-500 Hz alias check at dt=+0.0625
h, l = F[(250, 500)]; ci = int(round((tc + 0.0625) * fs)); r = rl(h, l, ci - m, ci + m)
for tau in (-7.3, -3.4, 0.5):
    k = np.argmin(abs(lags / fs * 1e3 - tau)); print(f"  250-500 dt+0.06: r(tau={lags[k]/fs*1e3:+.1f} ms) = {r[k]:+.3f}")
# signal-shaped residual check: correlate residual with signal template in each detector around merger
for i in ("H1", "L1"):
    s = whiten(1e21 * d[f"sig_{i}"], psd(1e21 * d[f"res_{i}"])); w = (t > tc - 0.3) & (t < tc + 0.1)
    sb = sosfiltfilt(butter(8, (30, 500), "bandpass", fs=fs, output="sos"), s)
    rr = sosfiltfilt(butter(8, (30, 500), "bandpass", fs=fs, output="sos"), W[i])
    print(f"  {i}: <res, sig>/<sig,sig> in [-0.3,+0.1] s = {np.dot(rr[w], sb[w]) / np.dot(sb[w], sb[w]):+.3f}")
