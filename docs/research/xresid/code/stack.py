"""Stacked coherence over 16 Hz GPS-comb harmonics vs offset grids; 1490.69 Hz time profile."""
import numpy as np
S = "/private/tmp/claude-501/s/888114121113/scratchpad/xresid"
for t in ("raw64", "z64"):
    R = np.load(f"{S}/coh_{t}.npz"); f = R["f"]; c0 = R["c0"]
    def stat(off, base=16.0, nmax=126, skip=(60,)):
        fr = base * np.arange(2, nmax + 1) + off
        idx = np.round((fr - f[0]) / (f[1] - f[0])).astype(int)
        return c0[idx[idx < len(c0)]].sum()
    s0 = stat(0.0, nmax=126)
    offs = np.arange(0.25, 15.75, 1 / 64)
    offs = offs[np.abs(offs - np.round(offs)) > 0.02]          # avoid integer-Hz grids
    null = np.array([stat(o) for o in offs])
    print(f"{t}: sum coh at 16n Hz (n=2..126) = {s0:.3f}; offset-grid null mean {null.mean():.3f} sd {null.std():.3f}, "
          f"z = {(s0 - null.mean()) / null.std():+.1f}, p = {(1 + (null >= s0).sum()) / (1 + len(null)):.3f}")
    s1 = stat(0.0, base=1.0, nmax=2000); n1 = np.array([stat(o, base=1.0, nmax=1990) for o in offs[offs < 1][::1]])
    print(f"   1 Hz grid (n=2..2000): {s1:.2f}; offset null {n1.mean():.2f} sd {n1.std():.2f} z={(s1 - n1.mean()) / n1.std():+.1f}")
# time profile of 1490.69 coherence: per-segment contribution
Z = np.load(f"{S}/z64.npz"); f = Z["f"]; ok = Z["ok"]; i = np.argmin(abs(f - 1490.6875))
for j in (i - 1, i, i + 1):
    x = Z["Z_H1"][ok, j] * np.conj(Z["Z_L1"][ok, j])
    cum = np.abs(np.cumsum(x)) ; ph = np.degrees(np.angle(x))
    print(f"{f[j]:.4f}: |sum|^2/N^2-ish coh-like {abs(x.sum())**2/(np.sum(abs(Z['Z_H1'][ok,j])**2)*np.sum(abs(Z['Z_L1'][ok,j])**2)):.3f}; "
          f"top-5 segment |x| share {np.sort(abs(x))[-5:].sum()/abs(x).sum():.2f}")
Z4 = np.load(f"{S}/coh_z4.npz"); f4 = Z4["f"]
for fr in (1490.5, 1490.75, 1024.0):
    k = np.argmin(abs(f4 - fr)); print(f"4 s bin {f4[k]}: coh {Z4['c0'][k]:.4f} slide mean {Z4['cs'][:, k].mean():.4f} max {Z4['cs'][:, k].max():.4f}")
