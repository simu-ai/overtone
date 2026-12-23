"""Whitened STFTs (Hann, 50 % overlap) of both residuals; time-varying PSD = block median over unprotected
segments (the PSD never reads protected samples: segments touching them are dropped before the median)."""
import sys, numpy as np
from scipy.signal.windows import hann

def stft(x, fs, T, keep_mask, edge=8.0):
    n = int(T * fs); hop = n // 2
    starts = np.arange(int(edge * fs), len(x) - n - int(edge * fs), hop)
    ok = np.array([keep_mask[s:s + n].all() for s in starts])
    w = hann(n, sym=False); norm = np.sqrt(np.sum(w ** 2) * fs / 2)
    X = np.empty((len(starts), n // 2 + 1), np.complex64)
    for i in range(0, len(starts), 64):
        idx = starts[i:i + 64]
        fr = np.stack([x[s:s + n] for s in idx]) * w
        X[i:i + 64] = np.fft.rfft(fr, axis=1) / norm
    return starts / fs, ok, X

def block_psd(X, ok, nblk):
    """PSD per time block of nblk segments: median over usable segments in the block (median-bias corrected),
    then assigned to every segment in the block. Usable-only: protected segments never enter."""
    P = np.abs(X) ** 2
    S = np.empty(X.shape, np.float32)
    for b in range(0, len(X), nblk):
        sl = slice(b, b + nblk)
        use = np.where(ok[sl])[0] + b
        if len(use) < 4:  # borrow neighbours
            use = np.where(ok[max(0, b - nblk):b + 2 * nblk])[0] + max(0, b - nblk)
        S[sl] = np.median(P[use], axis=0) / np.log(2)
    return S

if __name__ == "__main__":
    d = np.load(sys.argv[1]); out = sys.argv[2]; T = float(sys.argv[3]); nblk = int(sys.argv[4]); key = sys.argv[5] if len(sys.argv) > 5 else "res"
    fs = float(d["fs"])
    keep = d["mask_H1"] & d["mask_L1"]
    # extra margin: drop segments within 30 s of the merger from the hour statistics
    t = np.arange(len(keep)) / fs; tc = d["gps"] - d["t0_H1"]
    keep_stats = keep & (np.abs(t - tc) > 30)
    res = {}
    for ifo in ("H1", "L1"):
        ts, ok, X = stft(1e21 * d[f"{key}_{ifo}"], fs, T, keep_stats)
        S = block_psd(X, ok, nblk)
        res[f"Z_{ifo}"] = (X / np.sqrt(S)).astype(np.complex64)
        res[f"S_{ifo}"] = S.mean(axis=0)
        res["ok"] = ok; res["ts"] = ts
    res["f"] = np.fft.rfftfreq(int(T * fs), 1 / fs)
    np.savez(out, **res)
    print(len(ts), ok.sum())
