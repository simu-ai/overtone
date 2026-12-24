"""Quick look: H1-L1 delay. Network SNR^2 vs delay (free phase) and coherent (sky/psi/iota-consistent) profile."""
import sys, copy, pickle; sys.path.insert(0, 'docs/research/coherent/code')
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.signal import resample
from pycbc.filter import matched_filter, sigma
from overtone.core import Decomposition
from overtone.models.signal.model import SignalComponent, _condition, _series, SNR_EDGE
import coh
IFOS = ('H1', 'L1'); UP = 16
OUT = '/private/tmp/claude-501/s/888114121113/scratchpad/delaysign/'
res = {}
from pycbc.waveform import get_td_waveform
def tmpl(m1, m2, chi, s):
    hp, _ = get_td_waveform(approximant='IMRPhenomD', mass1=m1, mass2=m2, spin1z=chi, spin2z=chi, delta_t=s.delta_t, f_lower=20.0)
    hp.resize(len(s)); return hp.cyclic_time_shift(hp.start_time)
for spec in sys.argv[1:]:
    ev, *ov = spec.split(':')
    dec = Decomposition.load(f'data/runs/{ev}-generic_smart_filters.pkl')
    st = dec.states['signal']; gps = dec.event.gps
    clean = {i: dec.residual(i) + dec.templates['signal'][i] for i in IFOS}
    comp = SignalComponent(); z = {}; sig = {}
    for i in IFOS:
        s2 = copy.copy(dec.event.segments[i]); s2.data = clean[i]
        s = _condition(_series(s2, gps - 32, gps + 32))
        tpl = tmpl(*map(float, ov), s) if ov else comp._template(st[i].m1, st[i].m2, s)
        z[i] = matched_filter(tpl, s, psd=st[i].psd, low_frequency_cutoff=20.0).crop(SNR_EDGE, SNR_EDGE)
        sig[i] = float(sigma(tpl, psd=st[i].psd, low_frequency_cutoff=20.0))
    t0 = {i: dec.event.segments[i].t0 for i in IFOS}
    tpk = {i: t0[i] + st[i].t_peak for i in IFOS}
    # upsampled local series on a common grid around H1 peak
    loc = {i: coh.local(z[i], tpk['H1'], 0.06) for i in IFOS}
    tt = loc['H1'][0]; zH = loc['H1'][1]
    zL = np.interp(tt, loc['L1'][0], loc['L1'][1].real) + 1j * np.interp(tt, loc['L1'][0], loc['L1'][1].imag)
    dts = float(z['H1'].delta_t) / UP
    lags = np.arange(-int(0.012 / dts), int(0.012 / dts) + 1)
    # N(delta) = max_tL |zH(tL+delta)|^2 + |zL(tL)|^2, delta = tH - tL
    aH, aL = np.abs(zH) ** 2, np.abs(zL) ** 2
    mid = slice(len(tt) // 4, 3 * len(tt) // 4)
    N = np.array([np.max((np.roll(aH, -l) + aL)[mid]) for l in lags])
    delta = lags * dts * 1e3
    # local maxima of |z| per ifo within +-25 ms of H1 peak
    peaks = {}
    for i, a in (('H1', aH), ('L1', aL)):
        k = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:])) + 1
        k = k[np.abs(tt[k] - tpk['H1']) < 0.025]
        k = k[a[k] > 0.5 * a.max()]
        peaks[i] = [(round((tt[j] - tpk['H1']) * 1e3, 2), round(float(np.sqrt(a[j])), 2), round(float(np.angle(zH[j] if i == 'H1' else zL[j])), 2)) for j in k]
    # coherent: sky grid; profile max coherent rho2 vs delay
    r = coh.coherent(z, sig, tpk['H1'], gps, nsky=6144, npsi=18, nc=41)
    dHL = (r['dtc']['H1'] - r['dtc']['L1']) * 1e3
    pk = r['rho2'].max(axis=(1, 2))
    lw = r['logw']; m = lw.max(); W = np.exp(lw - m).sum(axis=(1, 2)); P = W / W.sum()
    kb = int(np.argmax(pk))
    # coherent best-point zv -> implied per-ifo times
    tc = r['tc'][kb]; tH_c = tc + r['dtc']['H1'][kb]; tL_c = tc + r['dtc']['L1'][kb]
    def at(i, t):
        ti, vi = loc[i]; return np.interp(t, ti, vi.real) + 1j * np.interp(t, ti, vi.imag)
    zc = {'H1': at('H1', tH_c), 'L1': at('L1', tL_c)}
    res[spec] = dict(m=tuple(map(float, ov)) if ov else (st['H1'].m1, st['H1'].m2), snr={i: st[i].snr for i in IFOS}, dt_free=(tpk['H1'] - tpk['L1']) * 1e3,
                   delta=delta, N=N, peaks=peaks, dHL=dHL, pk=pk, P=P, inc=r['inc'],
                   coh_best=dict(rho2=float(pk[kb]), dt=float(dHL[kb]), zc=zc, tH=tH_c, tL=tL_c),
                   post_dt=(float((P * dHL).sum()), float(np.sqrt((P * (dHL - (P * dHL).sum()) ** 2).sum()))),
                   free_rho2=float(sum(abs(st[i].snr) ** 2 for i in IFOS)), tpk=tpk)
    R = res[spec]
    print(spec, 'masses', R['m'], 'free dt', round(R['dt_free'], 2), 'free rho2', round(R['free_rho2'], 1),
          'scan max N', round(N.max(), 1), 'at', round(delta[N.argmax()], 2))
    print('   |z| local maxima (ms from H1 peak, |z|, phase):', peaks)
    print('   coherent best rho2', round(pk[kb], 1), 'dt', round(dHL[kb], 2), 'post dt mean/sd', [round(x, 2) for x in R['post_dt']],
          'P(dt>0)', round(float(P[dHL > 0].sum()), 3))
    print('   coherent-implied |z|:', {i: round(abs(v), 2) for i, v in zc.items()}, 'cost dN=', round(R['free_rho2'] - abs(zc['H1'])**2 - abs(zc['L1'])**2, 2))
    print('   N at delta=+1.1:', round(float(np.interp(1.1, delta, N)), 1), 'at -3.0:', round(float(np.interp(-3.0, delta, N)), 1))
    pickle.dump(res, open(OUT + 'scan_' + '_'.join(a.replace(':','-') for a in sys.argv[1:]) + '.pkl', 'wb'))
