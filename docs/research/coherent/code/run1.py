import sys; sys.path.insert(0, 'docs/research/coherent/code')
from coh import *
dec, st, clean = load()
gps = dec.event.gps; t0 = dec.event.segments['H1'].t0
z, sig = snr_series(dec, st, clean)
tH = t0 + st['H1'].t_peak; tL = t0 + st['L1'].t_peak
print('free: zH', st['H1'].snr, 'zL', st['L1'].snr, 'dt H-L ms', (tH - tL) * 1e3, 'sigma', sig)
free = abs(st['H1'].snr) ** 2 + abs(st['L1'].snr) ** 2
print('free network rho2', free, 'rho', free ** .5)
r = coherent(z, sig, tH, gps)
rho2 = r['rho2']; k = np.unravel_index(np.argmax(rho2), rho2.shape)
print('coherent max rho2', rho2.max(), 'rho', rho2.max() ** .5, 'incoh max', r['inc'].max(),
      'at ra,dec deg', np.degrees(r['ra'][k[0]]), np.degrees(r['dec'][k[0]]), 'psi', r['psi'][k[1]], 'c', r['c'][k[2]])
# posterior over sky (marginalise psi, c)
lw = r['logw']; m = lw.max(); W = np.exp(lw - m).sum(axis=(1, 2)); P = W / W.sum()
o = np.argsort(P)[::-1]; cum = np.cumsum(P[o]); pix = 41253 / len(P)
for q in (0.5, 0.9): print(f'{q:.0%} area deg2', (np.searchsorted(cum, q) + 1) * pix)
kmap = o[0]
print('MAP sky ra,dec deg', np.degrees(r['ra'][kmap]), np.degrees(r['dec'][kmap]))
# where is posterior mass: dec distribution
dd = np.degrees(r['dec']); print('P(dec<0)', P[dd < 0].sum(), 'P(dec<-40)', P[dd < -40].sum())
# delay ring
dHL = (r['dtc']['H1'] - r['dtc']['L1']) * 1e3
print('posterior mean delay H-L ms', (P * dHL).sum(), 'sd', np.sqrt((P * (dHL - (P * dHL).sum()) ** 2).sum()))
# deficit: max coherent over sky vs incoherent at same sky (best)
pk = rho2.max(axis=(1, 2)); print('max (inc - coh) at MAP sky', r['inc'][kmap] - pk[kmap], 'global inc-coh', r['inc'].max() - rho2.max())
# fraction of sky where coherent best ≥ free-1 (consistent) vs where the delay alone allows inc ≥ free-1
print('sky frac inc>=max-2', (r['inc'] >= r['inc'].max() - 2).mean(), 'coh>=max-2', (pk >= rho2.max() - 2).mean())
pickle.dump(dict(r=r, P=P, sig=sig, tH=tH, tL=tL, free=free, z={i: (z[i].numpy(), float(z[i].start_time), float(z[i].delta_t)) for i in IFOS}),
            open('/private/tmp/claude-501/s/888114121113/scratchpad/coherent/run1.pkl', 'wb'))
