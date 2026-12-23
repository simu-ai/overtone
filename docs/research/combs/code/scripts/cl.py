"""Comb-study helpers: data prep, complex epoch folding at period P with carrier offset delta, harmonic
amplitudes, template evaluation, local null per tooth."""
import numpy as np, os
from pathlib import Path
from overtone.dsp import fade_gaps
SCR = Path("/private/tmp/claude-501/s/888114121113/scratchpad/combs2")   # caches (ephemeral): copy scripts there and run
FS = 4096.0; N = 15728640; T = N / FS
T0 = 1126256896.0; GPS = 1126259462.4
TM = GPS - T0                       # merger, s from start
COL = {"H1": "#d6604d", "L1": "#4393c3"}

def load(ifo, kind="res"):
    return np.load(SCR / f"{kind}_{ifo}.npy")

def highpass(x, fc=10.0, width=4.0):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / FS)
    m = np.clip((f - (fc - width)) / width, 0, 1); m = np.sin(np.pi / 2 * m) ** 2
    return np.fft.irfft(X * m, len(x))

def prep(x, ok, fade=0.5, edge=2.0, fc=10.0):
    """Zero protected (ok False) samples + fade 0.5 s, taper ends, high-pass. Returns (y, use):
    use = samples with full weight (not faded, >= 2*edge from the ends)."""
    y, w = fade_gaps(x, ok, FS, fade)
    n = len(y); r = int(edge * FS); ramp = 0.5 * (1 - np.cos(np.pi * np.arange(r) / r))
    tw = np.ones(n); tw[:r] = ramp; tw[-r:] = ramp[::-1]
    y = highpass(y * tw, fc)
    use = (w == 1.0)
    use[:2 * r] = False; use[-2 * r:] = False
    return y, use

def exact_bins(P, M):
    """P*FS an integer and M equal to it: every sample sits exactly on a bin (no droop, no half-bin shift)."""
    return abs(P * FS - round(P * FS)) < 1e-6 and M == round(P * FS)

def fold(y, use, P, M, delta=0.0, chunk=1 << 21, t0=0.0):
    """Complex fold of y*exp(-2 pi i delta t) at period P into M phase bins (mean over used samples).
    Returns W (complex, length M) and counts."""
    S = np.zeros(M, complex); C = np.zeros(M)
    for s in range(0, len(y), chunk):
        sl = slice(s, min(len(y), s + chunk)); t = t0 + np.arange(sl.start, sl.stop) / FS
        u = use[sl]
        if not u.any(): continue
        tt = t[u]
        if exact_bins(P, M): b = np.mod(np.rint(tt / P * M).astype(np.int64), M)
        else: b = (np.mod(tt / P, 1.0) * M).astype(np.int64); b[b >= M] = M - 1
        z = y[sl][u] * (np.exp(-2j * np.pi * delta * tt) if delta else 1.0)
        S.real += np.bincount(b, weights=np.real(z), minlength=M)
        if delta: S.imag += np.bincount(b, weights=np.imag(z), minlength=M)
        C += np.bincount(b, minlength=M)
    return S / np.maximum(C, 1), C

def harmonics(W, K, exact=False):
    """a_k, k=0..K-1 such that data ~ Re[exp(2 pi i delta t) sum_k a_k exp(2 pi i k theta)] (k>=1 teeth; k=0 is
    the carrier itself when delta>0)."""
    M = len(W); k = np.arange(K)
    F = np.fft.fft(W)[:K] / M
    a = 2 * F if exact else 2 * F * np.exp(-1j * np.pi * k / M) / np.sinc(k / M)
    return a

def table(a, L):
    """g(theta) = sum_k a_k exp(2 pi i k theta) on L points (theta = j/L)."""
    G = np.zeros(L, complex); G[:len(a)] = a
    return np.fft.ifft(G) * L

def evaluate(a, P, delta=0.0, n=N, L=None, chunk=1 << 21, t0=0.0, times=None):
    """Re[exp(2 pi i delta t) g(t/P)] via cubic-free linear interpolation of an oversampled table."""
    K = len(a); L = L or int(2 ** np.ceil(np.log2(max(64, 32 * K))))
    g = table(a, L); g = np.r_[g, g[:1]]
    out = np.empty(n if times is None else len(times))
    for s in range(0, len(out), chunk):
        t = (t0 + np.arange(s, min(len(out), s + chunk)) / FS) if times is None else times[s:s + chunk]
        q = np.mod(t / P, 1.0) * L; j = q.astype(np.int64); j[j >= L] = L - 1; r = q - j
        v = g[j] * (1 - r) + g[j + 1] * r
        if delta: v = v * np.exp(2j * np.pi * delta * t)
        out[s:s + len(t)] = np.real(v)
    return out

def tooth_freqs(K, P, delta=0.0):
    return np.arange(K) / P + delta

def comb_amps(y, use, P, delta=0.0, fmax=2000.0, M=None):
    """Exact-frequency complex amplitudes of all teeth k/P+delta < fmax (k = 0..K-1): least-squares-equivalent
    DFT over the used samples, computed with a chirp-z transform (exact; the binned fold below aliases)."""
    from scipy.signal import czt
    K = int(np.floor((fmax - delta) * P)) + 1
    z = np.where(use, y, 0.0)
    A = czt(z, m=K, w=np.exp(-2j * np.pi / (P * FS)), a=np.exp(2j * np.pi * delta / FS))
    return 2 * A / use.sum(), None, None

def comb_amps_binned(y, use, P, delta=0.0, fmax=2000.0, M=None):
    """Binned epoch fold (kept for the record: aliases when P*FS is not an integer)."""
    K = int(np.floor((fmax - delta) * P)) + 1
    if M is None:
        M = round(P * FS) if abs(P * FS - round(P * FS)) < 1e-6 else int(2 ** np.ceil(np.log2(2.2 * K)))
    W, C = fold(y, use, P, M, delta)
    return harmonics(W, K, exact_bins(P, M)), W, C

NULL_OFF = np.array([-23, -19, -17, -13, -11, -7, 7, 11, 13, 17, 19, 23])   # in units of 1/T

def tooth_null(y, use, P, delta=0.0, fmax=2000.0, offsets=NULL_OFF):
    """Per tooth: |a|^2 at 12 integer-bin offsets (comb shifted rigidly). Returns array (len(off), K)."""
    out = []
    for o in offsets:
        a, _, _ = comb_amps(y, use, P, delta + o / T, fmax)
        out.append(np.abs(a) ** 2)
    k = min(len(o) for o in out)
    return np.array([o[:k] for o in out])
