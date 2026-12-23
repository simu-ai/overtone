"""Phase-tracked comb study: shared helpers.

Input: the comb study's L1 residual (raw - calibration - signal - mains v1.2, cached by combs/code/scripts/s0_base.py
in scratchpad/combs2) minus the prototype v0.2 template of the *other* L1 combs (1 Hz + 0.25, 0.1 Hz grid), i.e. the
partial residual the 1.9464 Hz comb sees.

Working domain: prepared exactly as CombComponent._prepare (protected samples zeroed, 0.5 s fade, 2 s end tapers,
10 Hz high-pass), whitened with the comb study's 16 s continuum (noise variance 1 per 4096 Hz sample), band-limited
below FD/2 and decimated by Q. Inner products over decimated samples times Q equal full-rate ones for band-limited
templates, so whitened gains are in the same units as the comb report.
"""
import sys, pickle
import numpy as np
from pathlib import Path

sys.path.insert(0, "/Users/thijs/Projects/overtone/docs/research/combs/code/scripts")
import overtone.models as om
if "/Users/thijs/Projects/overtone/docs/research/combs/code" not in om.__path__:
    om.__path__.append("/Users/thijs/Projects/overtone/docs/research/combs/code")
from cl import SCR as SCR0, FS, N, T, T0, GPS, TM, COL, prep  # noqa
from overtone.dsp import fade_gaps  # noqa

SCR = Path("/private/tmp/claude-501/s/888114121113/scratchpad/combs-phase")
SCR.mkdir(exist_ok=True, parents=True)
Q = 16
FD = FS / Q                     # 256 Hz
ND = N // Q
TD = np.arange(ND) / FD         # decimated times, s from segment start
D0 = 1.946428155                # prototype setting (Hz)
SB = 0.026525                   # sideband spacing (Hz)
PROT = (GPS - 4 - T0, GPS + 1 - T0)


def partial_residual():
    p = SCR / "partial_L1.npy"
    if p.exists():
        return np.load(p)
    from overtone.models.comb.model import CombComponent, CombState
    from overtone.core import Segment, Interval
    res = np.load(SCR0 / "res_L1.npy")
    st = pickle.load(open(SCR0 / "proto_state_L1.pkl", "rb"))
    seg = Segment(res, FS, T0, "L1", "GW150914", masks=(Interval(GPS - 4, GPS + 1),))
    comp = CombComponent()
    others = CombState([c for c in st.combs if not c.name.startswith("1.9464")])
    mine = CombState([c for c in st.combs if c.name.startswith("1.9464")])
    x = res - comp.template(others, seg)
    np.save(p, x)
    np.save(SCR / "proto19_tmpl_L1.npy", comp.template(mine, seg))
    pickle.dump(mine, open(SCR / "proto19_state_L1.pkl", "wb"))
    return x


def whiten_curve():
    z = np.load(SCR0 / "white_L1.npz")
    return z["f"], z["C"]


def wfilter(nfft, fs=FS, flo=12.0):
    f, C = whiten_curve()
    fh = np.fft.rfftfreq(nfft, 1 / fs)
    W = np.sqrt(2 / (FS * np.interp(fh, f, C)))
    W[fh < flo] = 0
    return fh, W


def mask_from(intervals):
    """Fit mask (True = usable) at full rate from intervals in s since segment start."""
    ok = np.ones(N, bool)
    for a, b in intervals:
        ok[max(0, int(np.floor(a * FS))):min(N, int(np.ceil(b * FS)))] = False
    return ok


def prep_white_dec(x, intervals=(PROT,)):
    """Prepared (as the comb component), whitened, band-limited (< FD/2), decimated data and its use mask."""
    ok = mask_from(intervals)
    y, use = prep(x, ok)
    X = np.fft.rfft(y)
    fh, W = wfilter(N)
    X *= W
    m = ND // 2 + 1
    Xd = X[:m].copy()
    Xd[-1] = 0
    yd = np.fft.irfft(Xd, ND) / Q
    # a decimated sample is usable if all full-rate samples it stands for are
    ud = use.reshape(ND, Q).all(1)
    return yd, ud


def dewhiten_up(md):
    """Whitened decimated template -> strain at full rate (for sigma / BNS)."""
    X = np.fft.rfft(md) * Q
    fh, W = wfilter(N)
    Y = np.zeros(N // 2 + 1, complex)
    Y[:len(X)] = X
    with np.errstate(divide="ignore", invalid="ignore"):
        Y = np.where(W > 0, Y / np.where(W > 0, W, 1), 0)
    return np.fft.irfft(Y, N)


def gain(y, m, sel):
    """Whitened gain (full-rate units) of template m on samples sel."""
    return Q * (np.sum(y[sel] ** 2) - np.sum((y[sel] - m[sel]) ** 2))
