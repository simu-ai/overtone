"""Zoom into the 1500-2000 Hz common block near t=3272 s: per 4 s segment correlation, lag, and per-ifo excess power."""
import numpy as np
S = "/private/tmp/claude-501/s/888114121113/scratchpad/xresid"
Z = np.load(f"{S}/z4.npz"); f = Z["f"]; ok = Z["ok"]; ts = Z["ts"]; H = Z["Z_H1"]; L = Z["Z_L1"]
taus = np.arange(-41, 42) / 4096
for b in ((1500, 2000), (1000, 1500), (600, 1000), (300, 600)):
    m = (f >= b[0]) & (f < b[1]); ph = np.exp(2j * np.pi * np.outer(f[m], taus))
    print(b)
    for k in np.where((ts > 3240) & (ts < 3340))[0]:
        h = H[k, m]; l = L[k, m]; r = np.real((h * np.conj(l)) @ ph) / np.sqrt((abs(h) ** 2).sum() * (abs(l) ** 2).sum())
        i = np.argmax(abs(r)); pH = (abs(h) ** 2).mean(); pL = (abs(l) ** 2).mean()
        flag = " <==" if abs(r[i]) > 0.06 or pH > 1.5 or pL > 1.5 else ""
        print(f"  t={ts[k]:7.1f} r={r[i]:+.3f} tau={taus[i]*1e3:+.1f}ms powH={pH:.2f} powL={pL:.2f}{flag}")
# null: distribution of per-segment max|r| in 1500-2000 over the hour
m = (f >= 1500) & (f < 2000); ph = np.exp(2j * np.pi * np.outer(f[m], taus))
h = H[:, m]; l = L[:, m]
r = np.abs(np.real((h * np.conj(l)) @ ph)) / np.sqrt((abs(h) ** 2).sum(1) * (abs(l) ** 2).sum(1))[:, None]
mx = r.max(1)[ok]; print("hour per-seg max|r| 1500-2000: 99%", np.quantile(mx, .99), "max", mx.max(), "top times", ts[ok][np.argsort(mx)[-5:]])
