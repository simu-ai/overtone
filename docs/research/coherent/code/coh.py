"""Quick look: coherent (sky/polarisation/inclination) signal model vs free per-detector SNRs, GW150914."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pickle, sys
from scipy.signal import resample
from pycbc.detector import Detector
from pycbc.filter import matched_filter, sigma
from pycbc.types import TimeSeries
from overtone.core import Decomposition
from overtone.models.signal.model import SignalComponent, _condition, _series, SNR_EDGE

RUN = '/private/tmp/claude-501/s/888114121113/scratchpad/run_v13.pkl'
IFOS = ('H1', 'L1')
UP = 16

def load():
    dec = Decomposition.load(RUN)
    st = dec.states['signal']
    clean = {i: dec.residual(i) + dec.templates['signal'][i] for i in IFOS}   # data minus known noise
    return dec, st, clean

def snr_series(dec, st, arrays, w=(-32, 32)):
    """complex SNR TimeSeries per ifo, same pipeline as the signal model (fixed masses, stored PSD)."""
    comp = SignalComponent(); out = {}; sig = {}
    for i in IFOS:
        seg = dec.event.segments[i]
        import copy; s2 = copy.copy(seg); s2.data = arrays[i]
        s = _condition(_series(s2, dec.event.gps + w[0], dec.event.gps + w[1]))
        tpl = comp._template(st[i].m1, st[i].m2, s)
        z = matched_filter(tpl, s, psd=st[i].psd, low_frequency_cutoff=20.0).crop(SNR_EDGE, SNR_EDGE)
        out[i] = z; sig[i] = float(sigma(tpl, psd=st[i].psd, low_frequency_cutoff=20.0))
    return out, sig

def local(z, tgps, half=0.03):
    """FFT-upsampled complex SNR around GPS tgps -> (times, values)."""
    dt = float(z.delta_t); k = int(round((tgps - float(z.start_time)) / dt)); h = int(half / dt)
    v = z.numpy()[k - h:k + h]; t0 = float(z.start_time) + (k - h) * dt
    vu = resample(v, len(v) * UP)
    return t0 + np.arange(len(vu)) * dt / UP, vu

def fib_sky(n):
    i = np.arange(n) + 0.5
    dec = np.arcsin(1 - 2 * i / n); ra = (np.pi * (1 + 5 ** 0.5) * i) % (2 * np.pi)
    return ra, dec

def coherent(z, sig, tH_guess, gps, nsky=12288, npsi=18, nc=41, tscan=0.012):
    """Grid over sky; per sky choose t_c maximising incoherent sum, then (psi, cos iota) grid with complex
    amplitude maximised analytically. Returns dict of maps and the best point."""
    ra, de = fib_sky(nsky)
    D = {i: Detector(i) for i in IFOS}
    dtc = {i: D[i].time_delay_from_earth_center(ra, de, gps) for i in IFOS}
    Fp0, Fx0 = {}, {}
    for i in IFOS: Fp0[i], Fx0[i] = D[i].antenna_pattern(ra, de, 0.0, gps)
    loc = {i: local(z[i], tH_guess, 0.04) for i in IFOS}
    tcs = tH_guess - dtc['H1'].mean() + np.arange(-tscan, tscan, float(z['H1'].delta_t) / UP)
    def at(i, t):  # interpolate upsampled series
        tt, vv = loc[i]; return np.interp(t, tt, vv.real) + 1j * np.interp(t, tt, vv.imag)
    # incoherent sum on (sky, tc)
    best_tc = np.empty(nsky); zv = {i: np.empty(nsky, complex) for i in IFOS}; inc = np.empty(nsky)
    for s in range(nsky):
        a = {i: at(i, tcs + dtc[i][s]) for i in IFOS}
        tot = sum(np.abs(a[i]) ** 2 for i in IFOS); k = np.argmax(tot)
        best_tc[s] = tcs[k]; inc[s] = tot[k]
        for i in IFOS: zv[i][s] = a[i][k]
    psi = np.arange(npsi) * (np.pi / 2) / npsi; c = np.linspace(-1, 1, nc)
    rho2 = np.empty((nsky, npsi, nc)); gn2 = np.empty((nsky, npsi, nc))
    for p, ps in enumerate(psi):
        num = 0; den = 0
        g = {}
        for i in IFOS:
            Fp = Fp0[i] * np.cos(2 * ps) + Fx0[i] * np.sin(2 * ps); Fx = -Fp0[i] * np.sin(2 * ps) + Fx0[i] * np.cos(2 * ps)
            g[i] = sig[i] * (Fp[:, None] * (1 + c[None] ** 2) / 2 - 1j * Fx[:, None] * c[None])
            num = num + np.conj(g[i]) * zv[i][:, None]; den = den + np.abs(g[i]) ** 2
        rho2[:, p] = np.abs(num) ** 2 / den; gn2[:, p] = den
    # posterior weight: uniform-in-volume amplitude prior (A^-4), Laplace over amplitude -> exp(rho2/2)|g|^3/rho^4
    logw = rho2 / 2 + 1.5 * np.log(gn2) - 2 * np.log(rho2)
    return dict(ra=ra, dec=de, inc=inc, rho2=rho2, logw=logw, psi=psi, c=c, tc=best_tc, zv=zv, dtc=dtc,
                Fp0=Fp0, Fx0=Fx0)
