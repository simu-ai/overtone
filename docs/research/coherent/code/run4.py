"""Null-stream excess-power detectability (band 30-350 Hz) + figures."""
import sys; sys.path.insert(0, 'docs/research/coherent/code')
exec(open('docs/research/coherent/code/run3.py').read().split("unit = sg(0)")[0])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sigd = snr_series(dec, st, clean)[1]; tLm = t0 + st['L1'].t_peak; tHm = t0 + st['H1'].t_peak
q = (st['H1'].snr / sigd['H1']) / (st['L1'].snr / sigd['L1']); T = q * np.exp(-2j * np.pi * f * (tHm - tLm))
PN = P['H1'] + np.abs(T) ** 2 * P['L1']
def stream(arrs, kind, lo=30, hi=350):
    cH, cL = win(arrs['H1'], 'H1'), win(arrs['L1'], 'L1'); b = (f >= lo) & (f < hi)
    XH, XL = np.fft.rfft(cH.numpy()), np.fft.rfft(cL.numpy())
    X = {'null': (XH - T * XL) / np.sqrt(PN), 'H1': XH / np.sqrt(P['H1']), 'L1': XL / np.sqrt(P['L1'])}[kind]
    y = np.fft.irfft(np.where(b, X, 0), n); t = float(cH.start_time) + np.arange(n) / fs - tHm
    m = (np.abs(t) > 6) & (np.abs(t) < 26); return t, y / y[m].std()
def stat(t, y, L=0.25):
    nb = int(L * fs); starts = np.arange(0, n - nb, nb // 4); tm = t[starts + nb // 2]
    E = np.array([np.sum(y[s:s + nb] ** 2) for s in starts]); off = E[(np.abs(tm) > 6) & (np.abs(tm) < 26)]
    on = np.sum(y[(t > -0.20) & (t <= 0.05)] ** 2); return on, np.mean(off >= on), np.percentile(off, [50, 95, 99.5])
res = {i: dec.residual(i) for i in IFOS}
cases = {'clean data': clean, 'residual (free fit)': res}
for snr in (8, 15):
    x = dict(clean); g = sg(tLm + 3e-3); x['L1'] = clean['L1'] + g * snr / opt_snr(g); cases[f'clean + L1 SG snr{snr} @+3ms'] = x
for name, arrs in cases.items():
    for kind in ('null', 'H1', 'L1'):
        if name == 'clean data' and kind != 'null': continue
        t, y = stream(arrs, kind); on, p, pc = stat(t, y)
        print(f'{name:28s} {kind:5s}: E_on {on:6.0f}  off p50/p95/p99.5 {pc.round(0)}  p(off>=on) {p:.3f}')
# signal leakage of this null stream: inject the fitted templates only
tt = {i: dec.templates['signal'][i] for i in IFOS}; t, y = stream(tt, 'null'); print('template-only null energy', np.sum(y[(t > -0.2) & (t <= .05)] ** 2) * 0 + np.sum((np.fft.irfft(np.where((f>=30)&(f<350), (np.fft.rfft(win(tt['H1'],'H1').numpy()) - T*np.fft.rfft(win(tt['L1'],'L1').numpy()))/np.sqrt(PN),0), n))**2))
# --- figure 1: TF maps (null stream, clean and with L1 glitch) + whitened residuals
from scipy.signal import spectrogram
fig, ax = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey=True)
panels = [('H1 residual (free fit)', res, 'H1'), ('L1 residual (free fit)', res, 'L1'),
          ('null stream H1 − T·L1 (data)', clean, 'null'), ('null stream + L1-only SG, SNR 15 @ +3 ms', cases['clean + L1 SG snr15 @+3ms'], 'null')]
for a, (ttl, arrs, kind) in zip(ax.ravel(), panels):
    t, y = stream(arrs, kind, 20, 512); m = (t > -1.2) & (t < 0.8)
    fr, tm, S = spectrogram(y[m], fs, nperseg=256, noverlap=240); S /= np.median(S[(fr > 30) & (fr < 400)])
    im = a.pcolormesh(tm + t[m][0], fr, S, vmin=0, vmax=12, cmap='viridis', shading='auto'); a.set_ylim(20, 400); a.set_title(ttl, fontsize=9)
    a.axvspan(-0.2, 0.05, color='w', alpha=0.0); a.axvline(0, color='w', lw=0.5, ls=':')
for a in ax[1]: a.set_xlabel('t − H1 merger [s]')
for a in ax[:, 0]: a.set_ylabel('Hz')
fig.colorbar(im, ax=ax, label='normalised power', shrink=0.8); fig.suptitle('GW150914: residuals and H1–L1 null stream (whitened, spectrogram)', fontsize=10)
fig.savefig('docs/research/coherent/tf_null.png', dpi=80)
# --- figure 2: sky posterior
R1 = pickle.load(open('/private/tmp/claude-501/s/888114121113/scratchpad/coherent/run1.pkl', 'rb')); r = R1['r']; Pp = R1['P']
fig = plt.figure(figsize=(8, 4.2)); a = fig.add_subplot(111, projection='mollweide')
ra = np.where(r['ra'] > np.pi, r['ra'] - 2 * np.pi, r['ra']); o = np.argsort(Pp)
inc = r['inc']; ring = inc >= inc.max() - 4
a.scatter(-ra[ring], r['dec'][ring], s=2, c='0.75', label='delay ring (incoh. ρ² within 4 of max)')
sc = a.scatter(-ra[o][-800:], r['dec'][o][-800:], s=4, c=np.log10(Pp[o][-800:]), cmap='magma')
a.scatter([-np.radians(80.9)], [np.radians(-69.8)], marker='*', s=80, c='c', label='LMC (published map lies along this arc)')
a.set_xticklabels([]); a.grid(alpha=.3); a.legend(fontsize=7, loc='lower right'); fig.colorbar(sc, label='log10 P (coherent, top 800 px)', shrink=0.7)
a.set_title('Coherent sky posterior (no calibration error): 90% area 74 deg²', fontsize=9)
fig.savefig('docs/research/coherent/sky.png', dpi=80)
