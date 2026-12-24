"""Leftover signal in the generic GW151226 residual: matched-filter the residual with the spinning template."""
import sys, copy; sys.path.insert(0, 'docs/research/delaysign/code'); sys.argv = ['x']
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from pycbc.filter import matched_filter, sigma
from pycbc.waveform import get_td_waveform
from overtone.core import Decomposition
from overtone.models.signal.model import SignalComponent, _condition, _series, SNR_EDGE
dec = Decomposition.load('data/runs/GW151226-generic_smart_filters.pkl'); st = dec.states['signal']; gps = dec.event.gps
def tmpl(m1, m2, chi, s):
    hp, _ = get_td_waveform(approximant='IMRPhenomD', mass1=m1, mass2=m2, spin1z=chi, spin2z=chi, delta_t=s.delta_t, f_lower=20.0)
    hp.resize(len(s)); return hp.cyclic_time_shift(hp.start_time)
comp = SignalComponent()
for i in ('H1', 'L1'):
    for name, arr in (('clean', dec.residual(i) + dec.templates['signal'][i]), ('residual', dec.residual(i))):
        s2 = copy.copy(dec.event.segments[i]); s2.data = arr
        s = _condition(_series(s2, gps - 32, gps + 32))
        for lab, tp in (('spin', tmpl(14.9, 8.4, 0.18, s)), ('nonspin11', comp._template(st[i].m1, st[i].m2, s))):
            z = matched_filter(tp, s, psd=st[i].psd, low_frequency_cutoff=20.0).crop(SNR_EDGE, SNR_EDGE)
            t = z.sample_times.numpy(); a = np.abs(z.numpy()); w = np.abs(t - gps) < 0.05
            off = (np.abs(t - gps) > 1) & (np.abs(t - gps) < 20)
            print(i, name, lab, 'max|z| near merger', round(a[w].max(), 2), 'off-source 99.9% |z|', round(np.quantile(a[off], 0.999), 2), 'max', round(a[off].max(), 2))
