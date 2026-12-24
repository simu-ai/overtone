"""Mains v1.3: edge-safe band-limit and the stochastic carrier envelope (research: docs/research/2026-12-24-uniform-r2b.md)."""
from dataclasses import fields, replace

import numpy as np
import pytest
from scipy.signal import welch

from overtone.core import Interval, Segment
from overtone.dsp import bandlimit
from overtone.models.mains import envelope as E
from overtone.models.mains.model import BANDLIMIT_TAPER, MainsComponent, MainsTrack
from overtone.models.mains.tracker import state_space

FS = 512
AM = {"so": 0.08, "f0": 0.21, "Q": 3.0, "kappa": 1.0}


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


def _sho(N, f0, Q, rms, seed):
    """A damped-oscillator process (drawn at 8 Hz and interpolated)."""
    rng = np.random.default_rng(seed)
    A, Qd, h, P0 = E._ss({"so": rms, "f0": f0, "Q": Q}, 1 / 8)
    L = np.linalg.cholesky(Qd + 1e-30 * np.eye(2))
    n8 = int(N / FS * 8) + 2
    x, out = np.linalg.cholesky(P0 + 1e-30 * np.eye(2)) @ rng.standard_normal(2), np.empty(n8)
    for k in range(n8):
        out[k] = h @ x
        x = A @ x + L @ rng.standard_normal(2)
    return np.interp(np.arange(N) / FS, np.arange(n8) / 8, out)


def _segment(T=256, seed=1, am=None, burst=None, masks=(), amp=(30.0, 0.5, 8.0)):
    N = FS * T
    t = np.arange(N) / FS
    phi = _wobble(N, seed)
    x = np.random.default_rng(seed + 100).standard_normal(N) + 50 * np.sin(2 * np.pi * 0.2 * t)
    m = np.zeros(N) if am is None else am
    for n, (a, th) in {1: (amp[0], 0.4), 2: (amp[1], -1.0), 3: (amp[2], 2.0)}.items():
        x += a * (1 + (m if n == 1 else 0)) * np.cos(n * (2 * np.pi * 60 * t + phi) + th)
    if burst is not None:
        w = (t >= burst[0]) & (t < burst[1])
        x[w] += 1000 * np.cos(2 * np.pi * 60.2 * t[w])          # hard-edged, ~1000 x the noise, at a sideband
    return Segment(x, FS, 1e9, "L1", "synthetic", masks=masks), t


def _same_state(a: MainsTrack, b: MainsTrack):
    def eq(u, v):
        if isinstance(u, dict):
            return u.keys() == v.keys() and all(eq(u[k], v[k]) for k in u)
        if isinstance(u, (list, tuple)):
            return len(u) == len(v) and all(eq(p, q) for p, q in zip(u, v))
        if hasattr(u, "__dataclass_fields__"):
            return all(eq(getattr(u, f.name), getattr(v, f.name)) for f in fields(u))
        if isinstance(u, np.ndarray):
            return np.array_equal(u, v, equal_nan=True)
        return u == v or (u != u and v != v)
    return eq(a, b)


def test_bandlimit_taper_keeps_the_ends():
    """The default tukey(n, 0.1) scales the ends down (20 s of a 400 s series); the mains band-limit taper does not."""
    t = np.arange(400 * FS) / FS
    x = np.cos(2 * np.pi * 60 * t)
    old, new = bandlimit(x, FS, 50, 190), bandlimit(x, FS, 50, 190, taper=BANDLIMIT_TAPER)
    k, mid = (t > 5) & (t < 6), (t > 195) & (t < 196)          # (the cos^2 mask scales 60 Hz by ~0.05 everywhere)
    ratio = lambda y: np.max(np.abs(y[k])) / np.max(np.abs(y[mid]))
    assert ratio(old) < 0.3
    assert ratio(new) == pytest.approx(1.0, abs=0.01)
    assert np.array_equal(bandlimit(x, FS, 50, 190), bandlimit(x, FS, 50, 190, taper=None))   # default unchanged


def test_no_edge_residue():
    """The line residue in the first/last 20 s is no larger than in the middle (v1.2: ~10x larger)."""
    seg, t = _segment(T=400, amp=(300.0, 0.5, 80.0))
    comp = MainsComponent({"envelope": None})
    r = seg.data - comp.template(comp.fit(seg), seg)

    def p60(sel):
        tt, rr = t[sel], r[sel]
        A = np.c_[np.cos(2 * np.pi * 60 * tt), np.sin(2 * np.pi * 60 * tt)]
        w = np.hanning(2 * FS)
        out = []
        for s0 in range(0, len(tt) - 2 * FS + 1, 2 * FS):
            sl = slice(s0, s0 + 2 * FS)
            c, *_ = np.linalg.lstsq(A[sl] * w[:, None], rr[sl] * w, rcond=None)
            out.append(c @ c)
        return np.mean(out)

    ends = p60((t > 3) & (t < 23)) + p60((t > 377) & (t < 397))
    mid = p60((t > 150) & (t < 170)) + p60((t > 220) & (t < 240))
    assert ends < 3 * mid + 1e-3


@pytest.fixture(scope="module")
def modulated():
    """512 s, 60 Hz line with a 0.21 Hz, Q 3, 8 % rms amplitude modulation, sidebands ~10x the floor in a 64 s
    Welch (L1 GW150914: ~4x); v1.3 auto vs envelope off."""
    T = 512
    seg, t = _segment(T=T, am=_sho(FS * T, 0.21, 3.0, 0.08, seed=5), amp=(2.0, 0.5, 8.0))   # L1-like SNR
    on, off = MainsComponent(), MainsComponent({"envelope": None})
    s_on, s_off = on.fit(seg), off.fit(seg)
    return seg, s_on, on.template(s_on, seg), off.template(s_off, seg)


def test_auto_gate_finds_the_modulation(modulated):
    seg, st, _, _ = modulated
    assert list(st.params["envelope"]) == [1]
    p = st.params["envelope"][1]["params"]["am"]
    assert p["f0"] == pytest.approx(0.21, abs=0.02)
    dll, gain, se = st.params["envelope_gate"][1]["am"]
    assert dll > 50 and gain > 0.05 and gain > 2 * se
    assert 2 not in st.params["envelope"] and 3 not in st.params["envelope"]


def test_envelope_removes_am_without_a_hole(modulated):
    """Most of the sideband excess goes, and the residual near 60 Hz stays at the noise floor (subtracting the
    smoother mean instead would leave a notch: see test_smoother_mean_would_leave_a_hole)."""
    seg, _, t_on, t_off = modulated
    f, P0 = welch(seg.data - t_off, FS, nperseg=64 * FS)
    _, P1 = welch(seg.data - t_on, FS, nperseg=64 * FS)
    ref = np.median(P0[(np.abs(f - 57.5) < 1) | (np.abs(f - 62.5) < 1)])
    sb = np.abs(np.abs(f - 60) - 0.21) < 0.06
    ex0, ex1 = np.mean(P0[sb]) / ref - 1, np.mean(P1[sb]) / ref - 1
    assert ex0 > 2.0
    assert ex1 < 0.3 * ex0
    assert np.mean(P1[np.abs(f - 60) < 0.5]) / ref > 0.8


def test_smoother_mean_would_leave_a_hole(modulated):
    """Why the square-root Wiener estimate: with flatten=False the residual near the carrier drops well below the floor."""
    seg, st, t_on, _ = modulated
    comp = MainsComponent()
    x, _ = comp._prepare(seg)
    e = E.fit_envelope(st, x, FS, 1, st.coeffs[0], st.params["envelope"][1]["params"], flatten=False)
    raw_tpl = t_on - E.envelope_template(st, 1, st.coeffs[0], st.params["envelope"][1], seg.times) \
        + E.envelope_template(st, 1, st.coeffs[0], e, seg.times)
    f, P = welch(seg.data - raw_tpl, FS, nperseg=64 * FS)
    _, Pf = welch(seg.data - t_on, FS, nperseg=64 * FS)
    ref = np.median(P[(np.abs(f - 57.5) < 1) | (np.abs(f - 62.5) < 1)])
    near = np.abs(f - 60) < 0.5
    assert np.mean(P[near]) / ref < 0.8 < 0.9 < np.mean(Pf[near]) / ref


def test_no_envelope_without_modulation():
    """On data with no modulation the gate keeps every harmonic out: same template as with the envelope off."""
    seg, _ = _segment(T=256)
    on, off = MainsComponent(), MainsComponent({"envelope": None})
    s_on = on.fit(seg)
    assert s_on.params["envelope"] == {}
    assert np.array_equal(on.template(s_on, seg), off.template(off.fit(seg), seg))


@pytest.mark.parametrize("seed, w0", [(0, 250.0), (1, 250.0), (2, 250.0),
                                     (1, 258.0), (2, 258.0), (3, 258.0)])   # 258-263 s: inside the gap 256-264 s
def test_protected_window_is_never_read(seed, w0):
    """Hard-edged burst (x1000 the noise) inside the protected window: full state (including the ML hyperparameters
    and gate statistics) and template identical to the bit, with the auto envelope active (seeds where it switches
    on), also with the window inside a held-out gap of the gate, as on GW150914. (The held-out gate is loosened: 512 s
    holds only 6 held-out gaps, too few for the 2-sigma requirement used on an hour.)"""
    T, amp = 512, (2.0, 0.5, 8.0)
    am = _sho(FS * T, 0.21, 3.0, 0.08, seed=10 + seed)
    mask = (Interval(1e9 + w0, 1e9 + w0 + 5.0, "protected"),)
    s0, _ = _segment(T=T, seed=seed, am=am, masks=mask, amp=amp)
    s1, _ = _segment(T=T, seed=seed, am=am, masks=mask, burst=(w0, w0 + 5.0), amp=amp)
    comp = MainsComponent({"envelope_gate": {"min_dlnl": 50.0, "min_gain": 0.0, "z": 0.0}})
    a, b = comp.fit(s0), comp.fit(s1)
    assert 1 in a.params["envelope"], a.params["envelope_gate"]     # the envelope is really on
    assert _same_state(a, b)
    assert np.array_equal(comp.template(a, s0), comp.template(b, s1))


def test_fixed_hyperparameters_and_old_states():
    """Fixed per-detector hyperparameters skip the gate; a v1.2 state (no 'envelope') still makes a template."""
    seg, _ = _segment(T=128)
    comp = MainsComponent({"envelope": {"L1": {1: {"am": AM}}}})
    st = comp.fit(seg)
    assert list(st.params["envelope"]) == [1] and st.params["envelope_gate"][1] is None
    old = replace(st, params={k: v for k, v in st.params.items() if k not in ("envelope", "envelope_gate")})
    plain = MainsComponent({"envelope": None})
    assert np.array_equal(plain.template(old, seg), plain.template(replace(st, params={**st.params, "envelope": {}}), seg))
    assert MainsComponent.version == "1.4.1"
    # a detector without an entry gets no envelope
    assert MainsComponent({"envelope": {"H1": "auto"}})._ifo_settings("L1")["envelope"] is None


def test_off_switch_is_v12():
    """envelope "off" (or None): no envelope term, same template as the envelope-free model."""
    seg, _ = _segment(T=128, am=_sho(FS * 128, 0.21, 3.0, 0.08, seed=5), amp=(2.0, 0.5, 8.0))
    off, none = MainsComponent({"envelope": "off"}), MainsComponent({"envelope": None})
    a, b = off.fit(seg), none.fit(seg)
    assert a.params["envelope"] == {} and MainsComponent.transfer(a) == {}
    assert np.array_equal(off.template(a, seg), none.template(b, seg))
    assert np.array_equal(off.template(a, seg), a.template(seg.times) + 0 * seg.times
                          + (off.template(a, seg) - a.template(seg.times)))   # (extra harmonics only)
    assert MainsComponent({"envelope": {"L1": "off"}}).fit(seg).params["envelope"] == {}


def test_transfer_function(modulated):
    """The state carries the in-band amplitude response 1 - G: reduced at the sidebands, ~1 well away from them."""
    _, st, _, _ = modulated
    f, g = MainsComponent.transfer(st)[1]
    assert np.all((g >= 0) & (g <= 1))
    sb = np.abs(np.abs(f - 60) - 0.21) < 0.03
    far = np.abs(f - 60) > 0.7
    assert g[sb].mean() < 0.6
    assert g[far].min() > 0.95


def test_gain_is_capped_by_the_model(modulated):
    """A stable line 0.7 Hz from the carrier, where the fitted modulation is below 0.1 of the noise, is excess the
    envelope model does not describe: the template must not take it (G from the data spectrum alone would be ~1
    there and take almost all of it). (At 0.5 Hz this synthetic modulation is still above 0.1 N: ~4 % is taken.)"""
    seg, st, _, _ = modulated
    t = seg.times
    line = 0.5 * np.cos(2 * np.pi * 59.3 * t + 0.3)
    seg2 = Segment(seg.data + line, FS, seg.t0, seg.ifo, seg.event, masks=seg.masks)
    comp = MainsComponent({"envelope": {"L1": {1: st.params["envelope"][1]["params"]}}})
    d = comp.template(comp.fit(seg2), seg2) - comp.template(comp.fit(seg), seg)
    assert abs(d @ line) / (line @ line) < 0.005


@pytest.mark.parametrize("p", [{"ss": 1e-12, "ts": 5.0, "so": 0.05, "f0": 0.21, "Q": 3.0, "kappa": 1.0},
                               {"ss": 0.02, "ts": 5.0, "so": 1e-12, "f0": 0.21, "Q": 3.0, "kappa": 1.0},
                               {"ss": 0.0, "ts": 5.0, "so": 0.0, "f0": 0.21, "Q": 3.0, "kappa": 1.0}])
def test_degenerate_channel(p):
    """A pure-noise channel kept with a negligible block (or none): finite estimate, no singular RTS step."""
    seg, _ = _segment(T=128, amp=(2.0, 0.5, 8.0))
    comp = MainsComponent({"envelope": {"L1": {1: {"am": p, "pm": p}}}})
    st = comp.fit(seg)
    e = st.params["envelope"][1]
    assert np.all(np.isfinite(e["m"])) and np.all(np.isfinite(e["d"]))
    assert np.all(np.isfinite(comp.template(st, seg)))


def test_refit_from_scratch_equals_driver_pass(modulated):
    """The fit does not depend on the pass history: fitting with a previous state gives the same state."""
    seg, st, _, _ = modulated
    assert _same_state(MainsComponent().fit(seg, previous=st), st)


def test_stationary_covariance_with_a_huge_time_scale():
    # v1.4.1: the ML can run a time scale off to ~1e18 s; the discrete Lyapunov system is then singular (GW190421 crash)
    A, Q, h, P0 = E._ss({"ss": 1.0, "ts": 1e18, "so": 0.0}, 0.25)
    np.testing.assert_allclose(P0, [[1.0]], rtol=1e-6)
    _, _, _, P1 = E._ss({"ss": 1.0, "ts": 30.0, "so": 0.0}, 0.25)    # normal case unchanged (discrete solve)
    np.testing.assert_allclose(P1, [[1.0]], rtol=1e-9)
