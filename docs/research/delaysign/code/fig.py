import pickle, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = {}
for f in glob.glob('/private/tmp/claude-501/s/888114121113/scratchpad/delaysign/scan_*.pkl'): R.update(pickle.load(open(f, 'rb')))
pub = {'GW150914': 6.9, 'GW151226': 1.1, 'GW170104': -3.0, 'GW170814': 8.0}
order = ['GW150914', 'GW151226', 'GW151226:14.9:8.4:0.18', 'GW170104', 'GW170814', 'GW190521']
fig, ax = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
for a, k in zip(ax.flat, order):
    r = R[k]; ev = k.split(':')[0]
    a.plot(r['delta'], np.sqrt(r['N']), color='#2a6fdb', lw=1.4, label='free phase: max_t |zH|²+|zL|²')
    # coherent profile: best coherent rho2 per 0.25 ms delay bin
    b = np.arange(-11, 11.01, 0.25); idx = np.digitize(r['dHL'], b)
    prof = [r['pk'][idx == j].max() if np.any(idx == j) else np.nan for j in range(1, len(b))]
    a.plot(b[:-1] + 0.125, np.sqrt(prof), color='#e07b39', lw=1.2, label='sky/ψ/ι-consistent')
    a.axvline(r['dt_free'] if ':' not in k else r['delta'][np.argmax(r['N'])], color='#2a6fdb', ls=':', lw=1)
    if ev in pub: a.axvline(pub[ev], color='k', ls='--', lw=1, label='published')
    a.set_title(k.replace(':14.9:8.4:0.18', ' 14.9+8.4, χ=0.18') + ('' if ':' in k else ' (run template)'), fontsize=9)
    a.axvspan(-10, -12, color='0.9'); a.axvspan(10, 12, color='0.9'); a.set_xlim(-12, 12)
    a.grid(alpha=.3)
for a in ax[1]: a.set_xlabel('H1 − L1 delay [ms]')
for a in ax[:, 0]: a.set_ylabel('network SNR')
ax[0, 0].legend(fontsize=7, loc='lower left')
fig.tight_layout(); fig.savefig('docs/research/delaysign/snr_vs_delay.png', dpi=90)
