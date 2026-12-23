"""Hour time x band map: max |r(tau)| over |tau|<=10 ms per 64 s block, vs time-slid L1 (same blocks)."""
import numpy as np
S = "/private/tmp/claude-501/s/888114121113/scratchpad/xresid"
BANDS = [(15, 30), (30, 60), (60, 120), (120, 300), (300, 600), (600, 1000), (1000, 1500), (1500, 2000)]
taus = np.arange(-41, 42) / 4096
out = {}
for tag in ("z4", "raw4"):
    Z = np.load(f"{S}/{tag}.npz"); f = Z["f"]; ok = Z["ok"]; H = Z["Z_H1"]; L = Z["Z_L1"]
    nb = len(ok) // 32
    def tmap(shift):
        Ls = np.roll(L, shift, axis=0); okk = ok & np.roll(ok, shift)
        M = np.zeros((len(BANDS), nb))
        for j, b in enumerate(BANDS):
            m = (f >= b[0]) & (f < b[1]); ph = np.exp(2j * np.pi * np.outer(f[m], taus))
            for k in range(nb):
                sl = slice(32 * k, 32 * k + 32); u = okk[sl]
                if u.sum() < 16: M[j, k] = np.nan; continue
                h = H[sl][u][:, m]; l = Ls[sl][u][:, m]
                csd = (h * np.conj(l)).sum(0); nrm = np.sqrt((abs(h) ** 2).sum() * (abs(l) ** 2).sum())
                M[j, k] = np.abs(np.real(csd @ ph)).max() / nrm
        return M
    M0 = tmap(0)
    rng = np.random.default_rng(5)
    Ms = np.array([tmap(int(s)) for s in rng.choice(np.r_[np.arange(40, 900), -np.arange(40, 900)], 30, replace=False)])
    q = np.nanquantile(Ms, 0.999, axis=(0, 2))
    out[tag] = (M0, Ms)
    print(tag, "blocks", nb)
    for j, b in enumerate(BANDS):
        z = (M0[j] - np.nanmean(Ms[:, j])) / np.nanstd(Ms[:, j])
        print(f"  {b}: cells>slide99.9% {np.nansum(M0[j] > q[j])} (expect {0.001*np.isfinite(M0[j]).sum():.2f}); "
              f"max z {np.nanmax(z):+.1f} at t={32*2*np.nanargmax(z)+8:.0f}s; mean M0 {np.nanmean(M0[j]):.4f} vs slides {np.nanmean(Ms[:, j]):.4f}")
np.savez(f"{S}/tfmap.npz", **{f"{k}_M0": v[0] for k, v in out.items()}, **{f"{k}_Ms": v[1] for k, v in out.items()})
