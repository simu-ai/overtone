"""Model and worth: (1) hump shape per quarter hour (stability); (2) stationary PSD-shape model fitted on half A,
tested on half B with the round-1 metric (64 s cells); (3) sigma / BNS range upper bound if the hump could be removed."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, "/Users/thijs/Projects/overtone/docs/research/combs/code/scripts")
from common import *
from fom import sigma2, bns_range
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.optimize import least_squares
x = load("L1", "res")
def welch(x, t0, t1, seg=50.0):
    a, b = int(t0 * FS), int(t1 * FS)
    f, t, P = stft(x[a:b], seg, step=seg / 2); t = t + t0
    g = good(t, seg / 2, guard=32); return f, np.median(P[g], 0) / np.log(2), g.sum()
def floorfit(f, a):
    m = ((f >= 52) & (f < 57)) | ((f >= 61.5) & (f < 63.5)); return np.polyfit(f[m], np.log(a[m]), 1)
def alor(q, f):
    A, f0, gl, gh = q; g_ = np.where(f < f0, gl, gh); return A / (1 + ((f - f0) / g_) ** 2)
print("(1) per quarter, 50 s Welch (0.02 Hz): asymmetric-Lorentzian hump on a log-linear floor, 56.5-59.6 Hz")
for t0 in (0, 960, 1920, 2880):
    f, a, nseg = welch(x, t0, t0 + 960)
    p = floorfit(f, a); r = a / np.exp(np.polyval(p, f)); m = (f > 56.5) & (f < 59.6)
    fit = least_squares(lambda q: alor(q, f[m]) + 1 - r[m], [1.2, 58.7, .8, .4], bounds=([0, 57.5, .05, .02], [5, 59.5, 3, 2]))
    J = fit.jac; cov = np.linalg.inv(J.T @ J) * np.mean(fit.fun ** 2); e = np.sqrt(np.diag(cov))
    q = fit.x; area = np.trapezoid(alor(q, f[m]), f[m])
    print(f"  {t0:4d}-{t0+960:4d} s ({nseg} segs): A {q[0]:.2f}+-{e[0]:.2f}  f0 {q[1]:.3f}+-{e[1]:.3f}  HWHM lo {q[2]:.2f}+-{e[2]:.2f} hi {q[3]:.2f}+-{e[3]:.2f}  area {area:.2f} floor-Hz  floor(58.6) {np.exp(np.polyval(p,58.6)):.2e}")
# (2) held-out
fA, aA, _ = welch(x, 0, 1920); fB, aB, _ = welch(x, 1920, 3840)
fc, tc, Pc = stft(x, 64.0); gA = good(tc, 32) & (tc < 1920); gB = good(tc, 32) & (tc >= 1920)
def ref4(P, g, f, hz):  # round-1 / gallery reference: per-bin median/ln2, running median over hz
    return median_filter(np.median(P[g], 0) / np.log(2), int(hz / (f[1] - f[0])) | 1, mode="nearest")
SA4 = ref4(Pc, gA, fc, 4.0); SA05 = ref4(Pc, gA, fc, 0.5); SA025 = ref4(Pc, gA, fc, 0.25)
# parametric: 4 Hz reference times (1 + hump) where the hump is fitted in A on the 4 Hz-normalised spectrum
mA = (fc > 56.5) & (fc < 59.6); rA = np.mean(Pc[gA] / SA4, 0)
qA = least_squares(lambda q: alor(q[:4], fc[mA]) + q[4] - rA[mA], [1, 58.7, .8, .4, 1], bounds=([0, 57.5, .05, .02, .5], [5, 59.5, 3, 2, 1.5])).x
SAp = SA4 * np.where((fc > 56) & (fc < 59.65), (alor(qA[:4], fc) + qA[4]), 1.0)
print("\n(2) held-out (fit/reference from 0-1920 s, metric on 1920-3840 s, 64 s cells). Hz-eq = sum(mean_t z - 1)*df")
print("    parametric hump in A (rel. 4 Hz ref): A %.2f f0 %.3f HWHM lo %.2f hi %.2f base %.2f" % tuple(qA))
for name, S in (("4 Hz running median (gallery/round-1)", SA4), ("4 Hz x parametric hump", SAp), ("0.5 Hz running median", SA05), ("0.25 Hz running median", SA025)):
    zB = np.mean(Pc[gB] / S, 0); zA = np.mean(Pc[gA] / S, 0)
    out = []
    for lo, hi in ((57.3, 59.7), (60.3, 62.0), (50, 100), (15, 300)):
        m = (fc >= lo) & (fc < hi) & ~((fc > 59.7) & (fc < 60.3))
        exB = np.sum(zB[m] - 1) * (fc[1] - fc[0]); exA = np.sum(zA[m] - 1) * (fc[1] - fc[0]); out.append(f"{lo}-{hi}: A {exA:+.2f} B {exB:+.2f}")
    # max of the 0.25 Hz-smoothed mean z in 56-60 (what the eye sees)
    sm = uniform_filter1d(zB, 16); mm = (fc > 56) & (fc < 59.7)
    print(f"  {name:40s} " + " | ".join(out) + f" | max 0.25Hz-avg z(B) 56-59.7: {sm[mm].max():.2f}")
# null for the held-out Hz-eq: Gaussian scatter of sum(mean z - 1) over a 2.4 Hz band with nB columns
nB = gB.sum(); nb = int(2.4 * 64)
print(f"  null sd of Hz-eq over 2.4 Hz with {nB} columns ~ {np.sqrt(nb * 1.5 / nB) / 64:.3f} (+ bias of the A-median reference: B/A level ratio)")
# (3) FOM upper bound
f, a = welch(x, 0, 3840, seg=100.0)[:2]
z = np.load(SCR + "fine_psd.npz"); fm = z["f"]; a = z["L1_res_med"]; am = z["L1_res_mean"]
p = floorfit(fm, a)
for nm, P in (("median", a), ("mean", am)):
    Q = P.copy(); m = (fm >= 57.3) & (fm < 59.7); Q[m] = np.minimum(Q[m], np.exp(np.polyval(floorfit(fm, P), fm[m])))
    ff = np.arange(0, 2048.0001, fm[1] - fm[0])
    # embed 20-400 Hz fine PSD into a full grid: outside use a 4 Hz-median continuation of the run PSD
    fW, PW = welch(x, 0, 3840, seg=100.0)[:2]
    PP = PW.copy(); i0 = np.searchsorted(fW, fm[0]); PP[i0:i0 + len(fm)] = P if nm == "median" else am
    QQ = PP.copy(); QQ[i0:i0 + len(fm)] = Q
    if nm == "mean":
        PP[i0:i0+len(fm)] = am
    s0, s1 = sigma2(fW, PP), sigma2(fW, QQ); b0, b1 = bns_range(fW, PP), bns_range(fW, QQ)
    print(f"\n(3) {nm} PSD: sigma(36+36) gain if 57.3-59.7 Hz were at the floor: {100*(np.sqrt(s1/s0)-1):+.3f} %;  BNS {b0:.2f} -> {b1:.2f} Mpc ({100*(b1/b0-1):+.3f} %)")
