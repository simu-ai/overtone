"""Null stream as discriminator: coherent extra structure (both ifos, GW-consistent) vs L1-only glitch."""
import sys; sys.path.insert(0, 'docs/research/coherent/code')
exec(open('docs/research/coherent/code/run4.py').read().split("res = {i")[0])
res = {i: dec.residual(i) for i in IFOS}
def sgH(tc, f0, Q=8.0):
    tt = (np.arange(seg['H1'].n) / fs) + t0 - tc; tau = Q / (np.sqrt(2) * np.pi * f0)
    m = np.abs(tt) < 6 * tau; x = np.zeros(seg['H1'].n); x[m] = np.exp(-tt[m] ** 2 / tau ** 2) * np.sin(2 * np.pi * f0 * tt[m]); return x
def to_L1(xH):   # strain in L1 for a GW whose H1 strain is xH: X_L = X_H / T (in-band; full-band division is fine, T has |T|>0)
    X = np.fft.rfft(xH); return np.fft.irfft(X / np.concatenate([T, np.ones(len(X) - len(T))])[:len(X)], len(xH))
# common structure: SG 250 Hz at H1 merger +5 ms, with GW-consistent L1 copy; scale to network optimal SNR
gH = sgH(tHm + 5e-3, 250.0)
# T is defined on the 64 s window grid; build the L1 copy within that window only
w0 = int(round((gps - 32 - t0) * fs)); m = slice(w0, w0 + int(64 * fs))
from numpy.fft import rfftfreq
fw = rfftfreq(int(64 * fs), 1 / fs); Tw = q * np.exp(-2j * np.pi * fw * (tHm - tLm))
gL = np.zeros_like(gH); gL[m] = np.fft.irfft(np.fft.rfft(gH[m]) / Tw, int(64 * fs))
def opt(x, i):
    X = np.fft.rfft(win(x, i).numpy()); return 4 * np.sum(np.abs(X[inb]) ** 2 / P[i][inb]) * df / fs ** 2
net = np.sqrt(opt(gH, 'H1') + opt(gL, 'L1'))
print('check H/L split of common SG: SNR H1 %.2f L1 %.2f' % (np.sqrt(opt(gH, 'H1')), np.sqrt(opt(gL, 'L1'))))
gl = sg(tLm + 3e-3, 250.0)
for snr in (6, 8, 12):
    a = snr / net; c = {'H1': res['H1'] + a * gH, 'L1': res['L1'] + a * gL}
    b = snr / np.sqrt(opt(gl, 'L1')); g = {'H1': res['H1'], 'L1': res['L1'] + b * gl}
    for name, arrs in ((f'common GW-like SG250 net snr{snr}', c), (f'L1-only SG250 snr{snr}', g)):
        out = []
        for kind in ('H1', 'L1', 'null'):
            t, y = stream(arrs, kind); on, p, pc = stat(t, y); out.append(f'{kind} {on - pc[0]:+5.0f} p={p:.3f}')
        print(f'{name:32s} excess over off-median: ' + ' | '.join(out))
