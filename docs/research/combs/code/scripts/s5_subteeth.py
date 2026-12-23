"""L1 1.9464 Hz comb sub-teeth: scan the sub-tooth spacing, per-tooth sub/main ratios (AM vs FM), using a
decimated (128 Hz) copy of the whitened L1 data (teeth < 60 Hz)."""
import numpy as np, pickle
from scipy.signal import czt
from wcv import *
yw, u = get_white("L1")
q = 32; fsd = FS / q
X = np.fft.rfft(np.where(u, yw, 0.0)); X[int(60 * T):] = 0          # band-limit to < 60 Hz, then decimate
yd = np.fft.irfft(X, N)[::q]; ud = u[::q]
D = 1.946428155
def amps(delta, K=31):
    z = np.where(ud, yd, 0.0)
    return 2 * czt(z, m=K, w=np.exp(-2j * np.pi * D / fsd), a=np.exp(2j * np.pi * delta / fsd)) / ud.sum()
k = np.arange(31); main = amps(0.0)
offs = np.arange(-23, 24, 2)
nul = np.array([np.abs(amps(o / T)) ** 2 for o in offs if abs(o) > 5])
noise = np.median(nul, 0) / np.log(2)
Zm = np.abs(main) ** 2 / noise
teeth = np.where((k * D > 15) & (Zm > 30))[0]
print("main teeth used:", np.round(k[teeth] * D, 3).tolist())
grid = np.linspace(0.020, 0.034, 561)
stack = {m: [] for m in (-2, -1, 1, 2)}
for ds in grid:
    for m in stack:
        a = amps(m * ds); stack[m].append(np.sum(np.abs(a[teeth]) ** 2 / noise[teeth]) - len(teeth))
for m in stack:
    s = np.array(stack[m]); i = np.argmax(s)
    print(f"m={m:+d}: best spacing {grid[i]*1e3:.3f} mHz, stacked sum(Z-1) {s[i]:.0f}; median over scan {np.median(s):.0f}")
best = grid[np.argmax(np.array(stack[1]) + np.array(stack[-1]))]
print("joint best spacing (m=+-1):", best * 1e3, "mHz -> period", 1 / best, "s;  Delta/spacing =", D / best)
res = {}
for m in (-3, -2, -1, 1, 2, 3):
    a = amps(m * best); Z = np.abs(a) ** 2 / noise; res[m] = a
    r = np.abs(a[teeth]) / np.abs(main[teeth])
    print(f"m={m:+d}: Z per tooth", np.round(Z[teeth], 1).tolist())
    print(f"      ratio |sub|/|main|", np.round(r, 2).tolist(), " corr(ratio, k) =", round(np.corrcoef(r, k[teeth])[0, 1], 2))
pickle.dump(dict(D=D, ds=best, main=main, sub=res, noise=noise, teeth=teeth, grid=grid, stack=stack), open(SCR / "subteeth.pkl", "wb"))
