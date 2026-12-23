"""L1-only sine-Gaussian injections: does coherence reject what the free model accepts?"""
import sys; sys.path.insert(0, 'docs/research/coherent/code')
from coh import *
from overtone.models.signal.model import _condition, _series
from pycbc.psd import interpolate
dec, st, clean = load(); R1 = pickle.load(open('/private/tmp/claude-501/s/888114121113/scratchpad/coherent/run1.pkl', 'rb'))
gps = dec.event.gps; fs = 4096.0; seg = dec.event.segments; t0 = seg['H1'].t0; half = int(0.010 * fs)
tplsig = {}
def win(arr, i):
    import copy; s2 = copy.copy(seg[i]); s2.data = arr; return _condition(_series(s2, gps - 32, gps + 32))
n = len(win(clean['L1'], 'L1')); f = np.fft.rfftfreq(n, 1 / fs); df = f[1] - f[0]; inb = (f >= 20) & (f < 1800)
P = {i: np.interp(f, np.arange(len(st[i].psd)) * st[i].psd.delta_f, st[i].psd.numpy()) for i in IFOS}
def sg(tc, f0=120.0, Q=8.0):
    tt = (np.arange(seg['L1'].n) / fs) + t0 - tc; tau = Q / (np.sqrt(2) * np.pi * f0)
    m = np.abs(tt) < 6 * tau; x = np.zeros(seg['L1'].n); x[m] = np.exp(-tt[m] ** 2 / tau ** 2) * np.sin(2 * np.pi * f0 * tt[m]); return x
def opt_snr(x):
    X = np.fft.rfft(win(x, 'L1').numpy()); return np.sqrt(4 * np.sum(np.abs(X[inb]) ** 2 / P['L1'][inb]) * df / fs ** 2)
def free_peak(z, tguess):
    """joint peak near tguess (+-30 ms), |tH-tL|<=10 ms -> (rho2, zH, zL, tH, tL)"""
    zh, zl = z['H1'], z['L1']; dt = float(zh.delta_t); kh0 = int(round((tguess - float(zh.start_time)) / dt))
    off = int(round((float(zl.start_time) - float(zh.start_time)) / dt)); best = (-1,)
    for kh in range(kh0 - 120, kh0 + 120):
        seg_l = np.abs(zl.numpy()[kh - off - half:kh - off + half + 1]) ** 2; j = int(np.argmax(seg_l))
        v = abs(zh[kh]) ** 2 + seg_l[j]
        if v > best[0]: best = (v, complex(zh[kh]), complex(zl[kh - off - half + j]), float(zh.sample_times[kh]), float(zl.sample_times[kh - off - half + j]))
    return best
def null_on(arrs, zH, zL, sig, tH, tL):
    q = (zH / sig['H1']) / (zL / sig['L1']); T = q * np.exp(-2j * np.pi * f * (tH - tL))
    cH, cL = win(arrs['H1'], 'H1'), win(arrs['L1'], 'L1')
    N = np.fft.rfft(cH.numpy()) - T * np.fft.rfft(cL.numpy()); PN = P['H1'] + np.abs(T) ** 2 * P['L1']
    y = np.fft.irfft(np.where(inb, N / np.sqrt(PN * fs / 2), 0), n); t = float(cH.start_time) + np.arange(n) / fs - tH
    y /= np.std(y[(np.abs(t) > 6) & (np.abs(t) < 26)])
    nb = int(0.25 * fs); starts = np.arange(0, n - nb, nb // 2); tm = t[starts + nb // 2]
    E = np.array([np.sum(y[s:s + nb] ** 2) for s in starts]); off = E[(np.abs(tm) > 6) & (np.abs(tm) < 26)]
    on = np.sum(y[(t > -0.20) & (t <= 0.05)] ** 2); return on, np.mean(off >= on), (on - off.mean()) / off.std()
def analyse(label, arrs, tguess, nsky=12288):
    z, sig = snr_series(dec, st, arrs)
    v, zH, zL, tH, tL = free_peak(z, tguess)
    r = coherent(z, sig, tH, gps, nsky=nsky); cmax = r['rho2'].max()
    lw = r['logw']; W = np.exp(lw - lw.max()).sum(axis=(1, 2)); Pp = W / W.sum(); o = np.argsort(Pp)[::-1]
    a90 = (np.searchsorted(np.cumsum(Pp[o]), 0.9) + 1) * 41253 / nsky
    on, p, zz = null_on(arrs, zH, zL, sig, tH, tL)
    # null with the *original* (uncontaminated) H/L relation from the run
    on0, p0, zz0 = null_on(arrs, st['H1'].snr, st['L1'].snr, sig, t0 + st['H1'].t_peak, t0 + st['L1'].t_peak) if label.startswith('A') else (np.nan,) * 3
    print(f'{label}: free rho2 {v:.1f} |zH| {abs(zH):.2f} |zL| {abs(zL):.2f} dt {1e3*(tH-tL):.2f} ms | coh max {cmax:.1f} '
          f'deficit {v - cmax:.2f} | MAP ra,dec {np.degrees(r["ra"][o[0]]):.0f},{np.degrees(r["dec"][o[0]]):.0f} 90% {a90:.0f} deg2 '
          f'| null(refit) z {zz:.1f} p {p:.3f} | null(orig rel) z {zz0:.1f} p {p0}', flush=True)
    return v, cmax
unit = sg(0); s1 = opt_snr(unit)
tLm = t0 + st['L1'].t_peak
res = {}
res['A0'] = analyse('A0 no injection', clean, t0 + st['H1'].t_peak)
for snr in (8, 15):
    for dt_ms in (-30, 3):
        x = dict(clean); x['L1'] = clean['L1'] + sg(tLm + dt_ms * 1e-3) * snr / opt_snr(sg(tLm + dt_ms * 1e-3))
        res[f'A{snr}{dt_ms}'] = analyse(f'A SG L1 snr{snr} at {dt_ms:+d} ms', x, t0 + st['H1'].t_peak)
# B: glitch alone, 15 s after merger, compared to same-detector background at random times
tg = gps + 15.0
for snr in (8, 15, 30):
    x = dict(clean); x['L1'] = clean['L1'] + sg(tg) * snr / opt_snr(sg(tg))
    res[f'B{snr}'] = analyse(f'B SG L1-only snr{snr}', x, tg, nsky=3072)
rng = np.random.default_rng(2); bg = []
z, sig = snr_series(dec, st, clean)
for tt in rng.uniform(-24, 24, 12) + gps:
    if abs(tt - gps) < 4: continue
    v, zH, zL, tH, tL = free_peak(z, tt); r = coherent(z, sig, tH, gps, nsky=3072); bg.append((v, v - r['rho2'].max()))
bg = np.array(bg); print('background free rho2 median/max', np.median(bg[:, 0]), bg[:, 0].max(), 'deficit median/max', np.median(bg[:, 1]), bg[:, 1].max())
