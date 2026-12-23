"""Null stream for the fitted H1/L1 relation: signal leakage, energy around merger vs off-source."""
import sys; sys.path.insert(0, 'docs/research/coherent/code')
from coh import *
from overtone.models.signal.model import _condition, _series
dec, st, clean = load(); R1 = pickle.load(open('/private/tmp/claude-501/s/888114121113/scratchpad/coherent/run1.pkl', 'rb'))
r, sig = R1['r'], R1['sig']; gps = dec.event.gps; fs = 4096.0
seg = dec.event.segments
def win(arr, i, w=(-32, 32)):
    import copy; s2 = copy.copy(seg[i]); s2.data = arr; return _condition(_series(s2, gps + w[0], gps + w[1]))
tplH = win(dec.templates['signal']['H1'], 'H1'); tplL = win(dec.templates['signal']['L1'], 'L1')
HH, HL = np.fft.rfft(tplH.numpy()), np.fft.rfft(tplL.numpy()); f = np.fft.rfftfreq(len(tplH), 1 / fs)
band = (f > 30) & (f < 300)
ratio = HH[band] / HL[band]
tau = st['H1'].t_peak - st['L1'].t_peak
ph = np.angle(ratio * np.exp(2j * np.pi * f[band] * tau))
a_emp = np.median(np.abs(ratio)); phi_emp = np.angle(np.mean(np.exp(1j * ph)))
q = (st['H1'].snr / sig['H1']) / (st['L1'].snr / sig['L1'])
print('template ratio: |a|', a_emp, 'phase', phi_emp, 'phase scatter', np.std(ph), '| q', abs(q), np.angle(q))
conj = abs(np.angle(np.exp(1j * (phi_emp - np.angle(q))))) > 0.5   # rfft convention vs snr convention
print('conj convention', conj)
def T_of(qq, tau_):
    qq = np.conj(qq) if conj else qq
    return qq * np.exp(-2j * np.pi * f * tau_)
# coherent MAP prediction (best rho2 point and also posterior-weighted spread)
rho2 = r['rho2']; k = np.unravel_index(np.argmax(rho2), rho2.shape)
def pred(s, p, ci):
    ps, c = r['psi'][p], r['c'][ci]; g = {}
    for i in IFOS:
        Fp = r['Fp0'][i][s] * np.cos(2 * ps) + r['Fx0'][i][s] * np.sin(2 * ps); Fx = -r['Fp0'][i][s] * np.sin(2 * ps) + r['Fx0'][i][s] * np.cos(2 * ps)
        g[i] = sig[i] * (Fp * (1 + c * c) / 2 - 1j * Fx * c)
    zz = np.array([r['zv'][i][s] for i in IFOS]); gg = np.array([g[i] for i in IFOS])
    K = np.vdot(gg, zz) / np.vdot(gg, gg); zh = K * gg
    return zh, (r['dtc']['H1'][s] - r['dtc']['L1'][s])
zh, tau_c = pred(*k)
print('coh MAP zhat', zh, 'free', st['H1'].snr, st['L1'].snr, 'tau coh ms', tau_c * 1e3)
# PSDs on rfft grid
from pycbc.psd import interpolate
P = {i: interpolate(st[i].psd, f[1] - f[0]).numpy() for i in IFOS}
P = {i: np.interp(f, np.arange(len(P[i])) * (f[1] - f[0]), P[i]) for i in IFOS}
df = f[1] - f[0]; inb = (f >= 20) & (f < 1800)
def null(XH, XL, T): return XH - T * XL, P['H1'] + np.abs(T) ** 2 * P['L1']
def snr2(X, PN): return 4 * np.sum(np.abs(X[inb]) ** 2 / PN[inb]) * df / fs ** 2
sH2 = snr2(HH, P['H1'])
Tf = T_of(q, tau)
for name, T in [('free', Tf), ('coh-MAP', T_of(zh[0] / sig['H1'] / (zh[1] / sig['L1']), tau_c))]:
    N, PN = null(HH, HL, T); print(f'leak {name}: null-stream signal SNR^2', snr2(N, PN), 'vs H1 template SNR^2', sH2)
# posterior spread of leakage: sample sky/psi/c by weight
lw = r['logw']; w = np.exp(lw - lw.max()).ravel(); w /= w.sum(); rng = np.random.default_rng(1)
leaks = []
for idx in rng.choice(w.size, 300, p=w):
    s, p, ci = np.unravel_index(idx, lw.shape); zz, tt = pred(s, p, ci)
    N, PN = null(HH, HL, T_of(zz[0] / sig['H1'] / (zz[1] / sig['L1']), tt)); leaks.append(snr2(N, PN))
print('leak over posterior: median, 90%', np.median(leaks), np.percentile(leaks, 90))
# null stream of the cleaned data (free T): whitened time series, energy in short windows
cH, cL = win(clean['H1'], 'H1'), win(clean['L1'], 'L1')
N, PN = null(np.fft.rfft(cH.numpy()), np.fft.rfft(cL.numpy()), Tf)
filt = np.where(inb, 1 / np.sqrt(PN * fs / 2), 0)   # unit-variance whitening
nw = np.fft.irfft(N * filt, len(cH)) ; nw /= np.std(nw[(np.arange(len(nw)) / fs > 4) & (np.arange(len(nw)) / fs < 26)])
def whiten_single(x, i):
    X = np.fft.rfft(x.numpy()); y = np.fft.irfft(X * np.where(inb, 1 / np.sqrt(P[i] * fs / 2), 0), len(x))
    return y / np.std(y[(np.arange(len(y)) / fs > 4) & (np.arange(len(y)) / fs < 26)])
resH = whiten_single(win(dec.residual('H1'), 'H1'), 'H1'); resL = whiten_single(win(dec.residual('L1'), 'L1'), 'L1')
t = float(cH.start_time) + np.arange(len(nw)) / fs - (R1['tH'])
L = 0.25; nb = int(L * fs)
def energies(y):
    ok = (np.abs(t) > 6) & (t > -26) & (t < 26)   # off-source: away from protected window / edges
    starts = np.arange(0, len(y) - nb, nb // 2); E = np.array([np.sum(y[s:s + nb] ** 2) for s in starts])
    tm = t[starts + nb // 2]; off = E[ok[starts + nb // 2]]
    on = np.sum(y[(t > -0.20) & (t <= 0.05)] ** 2)
    return on, off
for name, y in [('null', nw), ('resid H1', resH), ('resid L1', resL)]:
    on, off = energies(y); print(f'{name}: on-source E[-0.2,+0.05]s = {on:.0f} (exp {nb}), off median {np.median(off):.0f}, '
                                  f'p(off>=on) {np.mean(off >= on):.3f}, z {(on - off.mean()) / off.std():.2f}')
np.savez('/private/tmp/claude-501/s/888114121113/scratchpad/coherent/null.npz', t=t, nw=nw, resH=resH, resL=resL, Tf=Tf, f=f)
