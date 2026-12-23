"""Template-only mains harmonics (n >= 4) on the tracked phase."""
import numpy as np

from overtone.core import Interval, Segment
from overtone.models.mains.model import MainsComponent
from overtone.models.mains.tracker import state_space
from overtone.models.mains.witness import line_excess

FS, T = 2048, 128


def _synthetic(seed=2, tooth=0.0, burst=None, masks=()):
    rng = np.random.default_rng(seed)
    N = FS * T
    t = np.arange(N) / FS
    A, Q = state_space(13e-3, 21.0, 1 / FS)
    L = np.linalg.cholesky(Q + 1e-30 * np.eye(3))
    s = np.array([0.3, 0.01, 0.0])
    phi = np.empty(N)
    for k in range(N):
        phi[k] = s[0]
        s = A @ s + L @ rng.standard_normal(3)
    x = rng.standard_normal(N)
    for n, (a, th) in {1: (3.0, 0.4), 2: (0.2, -1.0), 3: (0.8, 2.0), 5: (0.3, 0.7), 7: (0.1, -2.0)}.items():
        x += a * np.cos(n * (2 * np.pi * 60 * t + phi) + th)
    x += tooth * np.cos(2 * np.pi * 240.0 * t + 1.1)          # a fixed comb tooth exactly at 4 x 60 Hz
    if burst is not None:
        w = (t >= burst[0]) & (t < burst[1])
        x[w] += 300 * np.cos(2 * np.pi * 300.5 * t[w])
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=masks), t


def test_extra_harmonics_removed():
    seg, _ = _synthetic()
    comp = MainsComponent()
    st = comp.fit(seg)
    kept = {h.n for h in st.params["extra"]}
    assert {5, 7} <= kept
    res = seg.data - comp.template(st, seg)
    k = slice(4 * FS, -4 * FS)
    assert line_excess(seg.data[k], FS, 300.0) > 20
    assert line_excess(res[k], FS, 300.0) < 1.5


def test_comb_tooth_not_absorbed():
    seg, t = _synthetic(tooth=0.3)
    comp = MainsComponent()
    st = comp.fit(seg)
    res = seg.data - comp.template(st, seg)
    k = slice(4 * FS, -4 * FS)
    # the tooth stays in the residual (it belongs to a comb model), at its full strength
    assert line_excess(res[k], FS, 240.0) > 0.8 * line_excess(seg.data[k], FS, 240.0)
    h4 = [h for h in st.params["extra"] if h.n == 4]
    if h4:
        assert abs(h4[0].fixed_amp - 0.3 / 2) < 0.03     # analytic amplitude of the cosine is 0.3/2


def test_extra_ignores_protected_samples():
    mask = (Interval(1e9 + 60, 1e9 + 64),)
    clean, _ = _synthetic(masks=mask)
    burst, _ = _synthetic(burst=(60, 64), masks=mask)
    comp = MainsComponent()
    a, b = comp.fit(clean), comp.fit(burst)
    assert [h.n for h in a.params["extra"]] == [h.n for h in b.params["extra"]]
    for ha, hb in zip(a.params["extra"], b.params["extra"]):
        np.testing.assert_allclose(hb.coeffs, ha.coeffs, rtol=1e-9, atol=0)
