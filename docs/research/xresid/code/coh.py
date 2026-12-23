"""Hour-integrated H1-L1 coherence per bin + time-slide null; band cross-correlation at physical lags."""
import sys, numpy as np
S = "/private/tmp/claude-501/s/888114121113/scratchpad/xresid"
BANDS = [(15, 60), (60, 300), (300, 1000), (1000, 2000)]

def coh_bins(Zh, Zl, ok, shift=0):
    """Magnitude-squared coherence per bin, L1 circularly slid by `shift` segments (usable segments only)."""
    idx = np.where(ok)[0]
    h = Zh[idx]; l = np.roll(Zl[idx], shift, axis=0)
    c = np.abs(np.sum(h * np.conj(l), 0)) ** 2 / (np.sum(np.abs(h) ** 2, 0) * np.sum(np.abs(l) ** 2, 0))
    return c, np.sum(h * np.conj(l), 0) / np.sqrt(np.sum(np.abs(h) ** 2, 0) * np.sum(np.abs(l) ** 2, 0))

def run(tag, nslide, minshift):
    d = np.load(f"{S}/{tag}.npz"); f = d["f"]; ok = d["ok"]
    Zh, Zl = d["Z_H1"], d["Z_L1"]
    sel = (f >= 10) & (f <= 2040); f = f[sel]; Zh = Zh[:, sel]; Zl = Zl[:, sel]
    c0, csd0 = coh_bins(Zh, Zl, ok)
    rng = np.random.default_rng(1)
    nok = ok.sum()
    shifts = rng.choice(np.r_[np.arange(minshift, nok // 2), -np.arange(minshift, nok // 2)], nslide, replace=False)
    cs = np.empty((nslide, len(f)), np.float32); csds = np.empty((nslide, len(f)), np.complex64)
    for i, s in enumerate(shifts):
        cs[i], csds[i] = coh_bins(Zh, Zl, ok, s)
    np.savez(f"{S}/coh_{tag}.npz", f=f, c0=c0, csd0=csd0, cs=cs, csds=csds, shifts=shifts, nok=nok)
    print(tag, "N usable segs", nok, "mean null coh", cs.mean(), "1/N", 1 / nok)

if __name__ == "__main__":
    tags = sys.argv[1:] or ["z4", "z64"]
    for t in tags:
        run(t, 200, 3) if not t.endswith("64") else run(t, 60, 2)   # >= 6 s / >= 64 s slides
