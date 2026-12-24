from dataclasses import replace

import numpy as np
import pytest

from overtone.core import Interval, Segment
from overtone.core.registry import get
from overtone.models.mains.model import COMPONENT, MainsComponent
from overtone.models.mains.tracker import state_space
from overtone.models.mains.witness import line_excess

FS, T = 512, 64


def _synthetic(seed=1, burst=None, masks=(), ifo="H1"):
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
    for n, (a, th) in {1: (3.0, 0.4), 2: (0.2, -1.0), 3: (0.8, 2.0)}.items():
        x += a * np.cos(n * (2 * np.pi * 60 * t + phi) + th)
    if burst is not None:
        w = (t >= burst[0]) & (t < burst[1])
        # hard-edged on purpose: unless the protected samples are zeroed before filtering, it rings through
        # the sharp 2 Hz baseband filter far outside its window
        x[w] += 300 * np.cos(2 * np.pi * 60.5 * t[w])
    return Segment(x, FS, 1e9, ifo, "synthetic", masks=masks), t


def test_fit_template_removes_lines():
    seg, t = _synthetic()
    comp = COMPONENT()
    tpl = comp.template(comp.fit(seg), seg)
    assert tpl.shape == (seg.n,) and tpl.dtype == np.float64
    k = slice(4 * FS, -4 * FS)
    assert line_excess((seg.data - tpl)[k], FS, 60.0) < 2.0


def test_exclude_respected():
    mask = (Interval(1e9 + 30, 1e9 + 34),)
    clean, _ = _synthetic(masks=mask)
    burst, _ = _synthetic(burst=(30, 34), masks=mask)
    comp = COMPONENT()
    c0, c1 = comp.fit(clean).coeffs, comp.fit(burst).coeffs
    np.testing.assert_allclose(c1, c0, rtol=1e-9, atol=0)


def test_footprint():
    bands = MainsComponent().footprint("H1").bands
    for b in [(59, 61), (119, 121), (179, 181)]:
        assert any(lo <= b[0] and hi >= b[1] for lo, hi in bands)


def test_registry_finds_mains():
    assert get("mains") is MainsComponent


def test_unknown_ifo_raises():
    seg, _ = _synthetic(ifo="V1")
    with pytest.raises(KeyError, match="V1"):
        MainsComponent().fit(seg)


def test_settings_overridable_per_ifo():
    comp = MainsComponent({"sigma": {"H1": 1e-2, "L1": 2e-2}})
    assert comp._ifo_settings("L1")["sigma"] == 2e-2


def test_calibrate_returns_settings():
    seg, _ = _synthetic()
    comp = MainsComponent()
    out = comp.calibrate([seg], maxiter=3)
    assert set(out) == set(comp.settings) and out["sigma"]["H1"] > 0
    assert out["sigma"]["L1"] == comp.settings["sigma"]["L1"]
    other, _ = _synthetic(ifo="L1")
    with pytest.raises(ValueError):
        comp.calibrate([seg, other], maxiter=1)


@pytest.mark.parametrize("fade, close", [(0.5, True), (0.0, False)])
def test_protected_edge_does_not_leak(fade, close):
    # A large low-frequency component (like the seismic part of real strain) turns a hard zero-fill edge into
    # a step whose band-passed tails swamp the lines; the fade next to the protected window removes it.
    # Harmonic 2 (amplitude 0.2, at the noise level) is left out: losing 5 s of data alone moves it by ~15%.
    seg, t = _synthetic()
    seg = seg.with_data(seg.data + 1e5 * np.sin(2 * np.pi * 0.7 * t + 0.3))
    masked = replace(seg, masks=(Interval(1e9 + 30, 1e9 + 34),))
    comp = MainsComponent({"fade": fade, "presence": None})     # without the fade the gate itself sees the step
    c0, c1 = comp.fit(seg).coeffs[[0, 2]], comp.fit(masked).coeffs[[0, 2]]
    err = np.max(np.abs(c1 - c0) / np.abs(c0))
    assert bool(err < 0.05) is close
