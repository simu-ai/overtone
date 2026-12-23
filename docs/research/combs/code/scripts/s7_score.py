"""Full-data fit of the chosen comb models in the strain domain; per-tooth line ratio before/after (hour-resolution
and 1/64 Hz Welch), sigma(36+36), BNS range; residual near 256 Hz."""
import numpy as np, pickle, sys, time
sys.path.insert(0, "/private/tmp/claude-501/s/888114121113/scratchpad/lines")
from fom import sigma2, bns_range
from wcv import *
from models import *
CHOICE = dict(x.split("=") for x in sys.argv[2:])   # comb=kind
ifo = sys.argv[1]
res = load(ifo); y, u = np.load(SCR / f"y_{ifo}.npy"), np.load(SCR / f"u_{ifo}.npy")
yw, _ = get_white(ifo)
tot = np.zeros(N); info = {}
for name, kind in CHOICE.items():
    t0 = time.time(); cb = Comb(name, yw, u)
    Aw = cb.amps(yw, u); Cw = cb.coefs(Aw, u, kind)            # selection/shrinkage decided in whitened units
    A = cb.amps(y, u)                                           # strain amplitudes at the same teeth
    C = [np.where(cw != 0, a * np.where(aw != 0, cw / np.where(aw != 0, aw, 1), 0), 0) for a, aw, cw in zip(A, Aw, Cw)]
    m = cb.template(C); tot += m
    info[name] = dict(kind=kind, parts=cb.parts, C=C, nteeth=sum(int((c != 0).sum()) for c in C), sec=time.time() - t0)
    print(name, kind, "teeth used", info[name]["nteeth"], f"fit+template {time.time()-t0:.1f}s", flush=True)
np.save(SCR / f"combtmpl_{ifo}.npy", tot)
def welch64(x):
    n = int(64 * FS); w = np.hanning(n); norm = FS * (w ** 2).sum(); P = []
    for s in range(0, N - n + 1, n // 2):
        if s + n > (TM - 30) * FS and s < (TM + 30) * FS: continue
        X = np.fft.rfft((x[s:s + n] - x[s:s + n].mean()) * w); P.append(2 * np.abs(X) ** 2 / norm)
    from scipy.signal._spectral_py import _median_bias
    P = np.array(P); return np.fft.rfftfreq(n, 1 / FS), np.median(P, 0) / _median_bias(len(P))
f, P0 = welch64(res); _, P1 = welch64(res - tot)
from scipy.ndimage import median_filter
Cn = median_filter(P0, size=257, mode="nearest")
s0, s1 = np.sqrt(sigma2(f, P0)), np.sqrt(sigma2(f, P1))
print(f"{ifo}: sigma(36+36) {100*(s1/s0-1):+.3f} %, BNS {bns_range(f,P0):.2f} -> {bns_range(f,P1):.2f} Mpc")
# per tooth ratio before/after (1/64 Hz bin at tooth), for used teeth
rows = []
for name, d in info.items():
    for p, c in zip(d["parts"], d["C"]):
        for i in np.nonzero(c)[0]:
            k = int(round(p["f"][i] * 64))
            rows.append((name, p["f"][i], P0[k] / Cn[k], P1[k] / Cn[k]))
rows = np.array([(r[1], r[2], r[3]) for r in rows]); names = [r[0] for r in rows] if False else None
pickle.dump(dict(f=f, P0=P0, P1=P1, Cn=Cn, rows=rows, info={k: dict(kind=v["kind"], nteeth=v["nteeth"]) for k, v in info.items()}),
            open(SCR / f"score_{ifo}.pkl", "wb"))
r0, r1 = rows[:, 1], rows[:, 2]
print(f"teeth: {len(rows)}; 1/64 Hz ratio median {np.median(r0):.2f} -> {np.median(r1):.2f}; teeth with ratio>2: {(r0>2).sum()} -> {(r1>2).sum()}; max {r0.max():.1f} -> {r1.max():.1f}")
