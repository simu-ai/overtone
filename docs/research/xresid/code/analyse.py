"""Per-band summary of hour coherence vs slides, band cross-correlation at lags, top coherent bins."""
import numpy as np
S = "/private/tmp/claude-501/s/888114121113/scratchpad/xresid"
BANDS = [(15, 60), (60, 300), (300, 1000), (1000, 2000)]

def lagcorr(csd, f, band, taus):
    m = (f >= band[0]) & (f < band[1])
    ph = np.exp(2j * np.pi * np.outer(taus, f[m]))
    return (np.real(csd[..., m] @ ph.T) / m.sum())      # [..., ntau]

import sys
for tag in (sys.argv[1:] or ["z4", "z64"]):
    d = np.load(f"{S}/coh_{tag}.npz"); f = d["f"]; c0 = d["c0"]; cs = d["cs"]; csd0 = d["csd0"]; csds = d["csds"]
    neff = 1 / cs.mean()
    print(f"\n=== {tag}: N_eff = {neff:.0f} (from slides)")
    phys = np.arange(-41, 42) / 4096.0
    for b in BANDS:
        m = (f >= b[0]) & (f < b[1])
        mc0 = c0[m].mean(); mcs = cs[:, m].mean(1)
        z = (mc0 - mcs.mean()) / mcs.std()
        thr = 1 - (1e-3 / m.sum()) ** (1 / (neff - 1))         # per-band 1e-3 FAP threshold (Gaussian)
        n0 = (c0[m] > thr).sum(); ns = (cs[:, m] > thr).sum(1)
        r0 = lagcorr(csd0, f, b, phys); rs = lagcorr(csds, f, b, phys)
        st0 = np.abs(r0).max(); sts = np.abs(rs).max(1)
        p = (1 + (sts >= st0).sum()) / (1 + len(sts))
        # full lag scan, 4 s FFT => lags up to +-2 s; check off-physical lags as extra null
        far = np.r_[np.arange(-1.9, -0.05, 1 / 4096), np.arange(0.05, 1.9, 1 / 4096)][::8] if tag == "z4" else np.r_[np.arange(-20, -0.05, 1 / 256), np.arange(0.05, 20, 1 / 256)][::16]
        rf = np.abs(lagcorr(csd0, f, b, far))
        tau_best = phys[np.argmax(np.abs(r0))] * 1e3
        print(f"{b}: mean coh {mc0:.2e} vs slides {mcs.mean():.2e}±{mcs.std():.1e} (z={z:+.1f}); "
              f"bins>thr: {n0} vs slides {ns.mean():.2f} (max {ns.max()}); "
              f"max|r| phys {st0:.4f} @ {tau_best:+.1f} ms (sign {np.sign(r0.flat[np.argmax(np.abs(r0))]):+.0f}), "
              f"slide p={p:.3f}, slide 95% {np.quantile(sts, .95):.4f}; off-lag max {rf.max():.4f} 95% {np.quantile(rf, .95):.4f}")
    # top bins overall
    thr_all = 1 - (1e-3 / len(f)) ** (1 / (neff - 1))
    idx = np.argsort(c0)[::-1][:40]
    print(f"global 1e-3 threshold coh > {thr_all:.4f}; bins above: {(c0 > thr_all).sum()}, slides mean {(cs > thr_all).sum(1).mean():.2f}")
    for i in idx[:40]:
        pslide = (1 + (cs[:, i] >= c0[i]).sum()) / (1 + len(cs))
        if c0[i] < thr_all * 0.7: break
        print(f"  f={f[i]:9.4f}  coh={c0[i]:.4f}  slides(bin) mean={cs[:, i].mean():.4f} max={cs[:, i].max():.4f} p_slide={pslide:.3f} phase={np.degrees(np.angle(csd0[i])):+.0f}")
