"""Tests for the proposed mains v1.3 (edge-safe band-limit + carrier envelope). Run against the patched copy:

    MAINS_V13=/private/tmp/claude-501/s/888114121113/scratchpad/uniform-r2b/pkg uv run pytest docs/research/uniform-r2b/code/test_mains_v13.py

(after `git apply` of mains_v13.patch they also run as-is against src with MAINS_V13 unset; import name below)."""
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

if os.environ.get("MAINS_V13"):
    sys.path.insert(0, os.environ["MAINS_V13"])
    from mains_v13.model import MainsComponent, _bandlimit
    from mains_v13 import envelope as E
    from mains_v13.tracker import state_space
else:
    from overtone.models.mains.model import MainsComponent, _bandlimit
    from overtone.models.mains import envelope as E
    from overtone.models.mains.tracker import state_space
from overtone.core import Interval, Segment
from overtone.dsp import bandlimit

FS = 512


def _wobble(N, seed, sigma=13e-3, ell=21.0):
    rng = np.random.default_rng(seed)
    A, Q = state_space(sigma, ell, 1 / FS)
    L = np.linalg.cholesky(Q + 1e-30 * np.eye(3))
    s = np.array([0.3, 0.0, 0.0])
    phi = np.empty(N)
    for k in range(N):
        phi[k] = s[0]
        s = A @ s + L @ rng.standard_normal(3)
    return phi


def _sho(N, fs, f0, Q, rms, seed):
    """Damped-oscillator process (AR(2) at the full rate is too stiff; draw it at 8 Hz and interpolate)."""
    rng = np.random.default_rng(seed)
    p = {"so": rms, "f0": f0, "Q": Q}
    A, Qd, h, P0 = E._ss(p, 1 / 8)
    L = np.linalg.cholesky(Qd + 1e-30 * np.eye(2))
    n8 = int(N / fs * 8) + 2
    x, out = np.linalg.cholesky(P0 + 1e-30 * np.eye(2)) @ rng.standard_normal(2), np.empty(n8)
    for k in range(n8):
        out[k] = h @ x
        x = A @ x + L @ rng.standard_normal(2)
    return np.interp(np.arange(N) / fs, np.arange(n8) / 8, out)


def _segment(T=256, seed=1, am=None, burst=None, masks=(), ifo="H1", amp=(30.0, 0.5, 8.0)):
    N = FS * T
    t = np.arange(N) / FS
    phi = _wobble(N, seed)
    rng = np.random.default_rng(seed + 100)
    x = rng.standard_normal(N) + 50 * np.sin(2 * np.pi * 0.2 * t)          # strong low-frequency content
    m = np.zeros(N) if am is None else am
    for n, (a, th) in {1: (amp[0], 0.4), 2: (amp[1], -1.0), 3: (amp[2], 2.0)}.items():
        x += a * (1 + (m if n == 1 else 0)) * np.cos(n * (2 * np.pi * 60 * t + phi) + th)
    if burst is not None:
        w = (t >= burst[0]) & (t < burst[1])
        x[w] += 300 * np.cos(2 * np.pi * 60.2 * t[w])
    return Segment(x, FS, 1e9, ifo, "synthetic", masks=masks), t


def test_bandlimit_keeps_the_ends():
    """dsp.bandlimit (tukey 0.1) scales the strain down over the first/last 5 % of the segment (on an hour: to 4 %
    at 24 s); the mains band-limit keeps it beyond its 2 s taper."""
    T = 400
    t = np.arange(T * FS) / FS
    x = np.cos(2 * np.pi * 60 * t)
    old, new = bandlimit(x, FS, 50, 190), _bandlimit(x, FS, 50, 190)
    k, mid = (t > 5) & (t < 6), (t > 195) & (t < 196)     # (the cos^2 mask itself scales 60 Hz by ~0.05)
    ratio = lambda y: np.max(np.abs(y[k])) / np.max(np.abs(y[mid]))
    assert ratio(old) < 0.3                  # tukey(n, 0.1) of 400 s: a 20 s taper
    assert ratio(new) == pytest.approx(1.0, abs=0.01)


def test_no_edge_residue():
    """The line residue in the first/last 20 s is no larger than in the middle (v1.2: much larger)."""
    seg, t = _segment(T=400, amp=(300.0, 0.5, 80.0))
    comp = MainsComponent()
    r = seg.data - comp.template(comp.fit(seg), seg)

    def p60(sel):
        tt = t[sel]
        A = np.c_[np.cos(2 * np.pi * 60 * tt), np.sin(2 * np.pi * 60 * tt)]
        # line power left at 60 +- 0.5 Hz in noise units, via a short-time projection per 2 s
        out = []
        for s0 in range(0, len(tt) - 2 * FS + 1, 2 * FS):
            w = np.hanning(2 * FS)
            seg_ = slice(s0, s0 + 2 * FS)
            c, *_ = np.linalg.lstsq(A[seg_] * w[:, None], r[sel][seg_] * w, rcond=None)
            out.append(c @ c)
        return np.mean(out)

    ends = p60((t > 3) & (t < 23)) + p60((t > 377) & (t < 397))
    mid = p60((t > 150) & (t < 170)) + p60((t > 220) & (t < 240))
    assert ends < 3 * mid + 1e-3


def test_envelope_removes_am_without_a_hole():
    """A 0.21 Hz, Q 3, 8 % rms amplitude modulation of the 60 Hz line: the envelope stage removes most of the
    sideband excess and the residual near 60 Hz stays at the noise floor (no notch)."""
    T = 512
    N = FS * T
    am = _sho(N, FS, 0.21, 3.0, 0.08, seed=5)
    seg, t = _segment(T=T, am=am, amp=(30.0, 0.5, 8.0))
    params = {1: {"am": {"so": 0.08, "f0": 0.21, "Q": 3.0, "kappa": 1.0}}}
    base = MainsComponent({"envelope": {"H1": {}}})
    comp = MainsComponent({"envelope": {"H1": params}})
    r0 = seg.data - base.template(base.fit(seg), seg)
    r1 = seg.data - comp.template(comp.fit(seg), seg)
    from scipy.signal import welch
    f, P0 = welch(r0, FS, nperseg=64 * FS)
    _, P1 = welch(r1, FS, nperseg=64 * FS)
    ref = np.median(P0[(np.abs(f - 57.5) < 1) | (np.abs(f - 62.5) < 1)])
    sb = (np.abs(np.abs(f - 60) - 0.21) < 0.06)
    ex0, ex1 = np.mean(P0[sb]) / ref - 1, np.mean(P1[sb]) / ref - 1
    assert ex0 > 2.0                       # the modulation is visible
    assert ex1 < 0.3 * ex0                 # most of it removed
    near = np.abs(f - 60) < 0.5
    assert np.mean(P1[near]) / ref > 0.8   # no hole


def test_envelope_ignores_protected_window():
    """Hard-edged burst inside the protected window: the template (envelope included) is identical to the bit."""
    T = 256
    am = _sho(FS * T, FS, 0.21, 3.0, 0.08, seed=7)
    mask = (Interval(1e9 + 120.0, 1e9 + 125.0, "protected"),)
    params = {"envelope": {"H1": {1: {"am": {"so": 0.08, "f0": 0.21, "Q": 3.0, "kappa": 1.0},
                                      "pm": {"ss": 0.02, "ts": 10.0, "kappa": 1.0}}}}}
    s0, _ = _segment(T=T, am=am, masks=mask)
    s1, _ = _segment(T=T, am=am, masks=mask, burst=(121.0, 124.0))
    comp = MainsComponent(params)
    a = comp.template(comp.fit(s0), s0)
    b = comp.template(comp.fit(s1), s1)
    assert np.array_equal(a, b)


def test_defaults_and_old_states():
    """H1 has no envelope by default; a v1.2 state (no 'envelope' entry) still makes a template."""
    seg, _ = _segment(T=128)
    comp = MainsComponent()
    st = comp.fit(seg)
    assert st.params["envelope"] == {}
    old = replace(st, params={k: v for k, v in st.params.items() if k != "envelope"})
    assert np.array_equal(comp.template(old, seg), comp.template(st, seg))
    assert MainsComponent.version == "1.3"
    assert 1 in MainsComponent.default_settings()["envelope"]["L1"]
