"""Is the 115-119 Hz L1 hump the second harmonic of the 57.6-59.3 Hz hump?
(i) power coupling: Spearman correlation over 8 s frames of power at f1 (57-60 Hz) with power at f2 (113-121 Hz),
    summarised along the ridge f2 = 2 f1 vs off-ridge (f2 = 2 f1 + d) as null;
(ii) phase coupling: b(f1) = |<X(f1)^2 conj X(2 f1)>| / sqrt(<|X(f1)|^4><|X(2f1)|^2>), null = frame-shifted X(2f1).
Also the same for f2 = f1 + 60 (sum with the carrier) as an alternative ridge."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from scipy.stats import rankdata
ifo = sys.argv[1] if len(sys.argv) > 1 else "L1"
sec = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
n = int(sec * FS); step = n // 2; w = np.hanning(n)
x = load(ifo, "res")
st = np.arange(0, len(x) - n + 1, step); t = (st + n / 2) / FS; st = st[good(t, sec / 2)]
fr = np.fft.rfftfreq(n, 1 / FS); df = fr[1]
i1 = np.where((fr >= 56.0) & (fr < 60.5))[0]
i2 = np.where((fr >= 112.0) & (fr < 121.0))[0]
X = np.array([np.fft.rfft(x[s:s + n] * w)[: i2[-1] + 1] for s in st])
A1 = np.abs(X[:, i1]) ** 2; A2 = np.abs(X[:, i2]) ** 2
R1 = np.apply_along_axis(rankdata, 0, A1); R2 = np.apply_along_axis(rankdata, 0, A2)
R1 = (R1 - R1.mean(0)) / R1.std(0); R2 = (R2 - R2.mean(0)) / R2.std(0)
C = R1.T @ R2 / len(st)       # Spearman matrix f1 x f2
np.savez(SCR + f"harm_{ifo}_{int(sec)}.npz", C=C, f1=fr[i1], f2=fr[i2])
print(f"{ifo}, {sec:.0f} s frames: {len(st)}; Spearman sd (null) ~ {1/np.sqrt(len(st)/1.5):.3f}")
def ridge(d_hz, lo=57.5, hi=59.5):
    vals = []
    for a, f1 in enumerate(fr[i1]):
        if not (lo <= f1 < hi): continue
        j = np.argmin(np.abs(fr[i2] - (2 * f1 + d_hz)))
        if abs(fr[i2][j] - (2 * f1 + d_hz)) < df / 2: vals.append(C[a, j])
    return np.mean(vals), len(vals)
r0, nr = ridge(0.0)
offs = [ridge(d)[0] for d in np.arange(-3, 3.01, 0.5) if abs(d) > 0.4]
print(f"  ridge f2=2f1 (57.5-59.5): mean rho {r0:+.3f} over {nr} bins;  off-ridge (d=+-0.5..3 Hz) {np.mean(offs):+.3f} +- {np.std(offs):.3f}")
for lo, hi in ((56, 57.5), (59.5, 60.4)):
    print(f"  ridge in control f1 {lo}-{hi}: {ridge(0.0, lo, hi)[0]:+.3f}")
# block correlation of band power
b1 = A1[:, (fr[i1] >= 57.6) & (fr[i1] < 59.3)].mean(1); b2 = A2[:, (fr[i2] >= 114.8) & (fr[i2] < 119.2)].mean(1)
from scipy.stats import spearmanr
rng = np.random.default_rng(0)
r = spearmanr(b1, b2)[0]; nul = [spearmanr(b1, np.roll(b2, s))[0] for s in rng.integers(30, len(b1) - 30, 300)]
print(f"  band powers 57.6-59.3 vs 114.8-119.2: rho {r:+.3f}, shift-null sd {np.std(nul):.3f}")
# phase coupling
bs = []; bn = []
for a, f1 in enumerate(fr[i1]):
    j = np.argmin(np.abs(fr - 2 * f1)); jj = np.where(i2 == j)[0]
    if len(jj) == 0: continue
    u = X[:, i1[a]] ** 2; v = X[:, j]
    b = np.abs(np.mean(u * np.conj(v))) / np.sqrt(np.mean(np.abs(u) ** 2) * np.mean(np.abs(v) ** 2))
    nb = np.mean([np.abs(np.mean(u * np.conj(np.roll(v, s)))) / np.sqrt(np.mean(np.abs(u) ** 2) * np.mean(np.abs(v) ** 2)) for s in rng.integers(30, len(v) - 30, 20)])
    bs.append((f1, b, nb))
bs = np.array(bs)
for lo, hi in ((56, 57.5), (57.6, 59.3), (59.3, 60.4)):
    m = (bs[:, 0] >= lo) & (bs[:, 0] < hi)
    print(f"  phase coupling X(f)^2 X*(2f), f {lo}-{hi}: mean b {bs[m,1].mean():.3f}  null {bs[m,2].mean():.3f}  max b {bs[m,1].max():.3f} at {bs[m,0][np.argmax(bs[m,1])]:.3f}")
