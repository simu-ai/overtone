import numpy as np

from overtone.core import Interval, Segment
from overtone.models.comb.model import COMPONENT, CombComponent

FS, T = 4096, 256


def _settings():
    return {"combs": {"H1": (("c", 1.7, 0.3, 0.05, (1,)),)}, "exclude": {"H1": ()}, "fmin": 15.0, "fmax": 400.0}


def _synthetic(burst=False, seed=0, masks=()):
    rng = np.random.default_rng(seed)
    t = np.arange(FS * T) / FS
    x = rng.standard_normal(t.size)
    truth = np.zeros_like(t)
    for k, amp in ((12, 0.08), (40, 0.05), (101, 0.03), (200, 0.004)):       # last tooth sub-threshold
        truth += amp * np.cos(2 * np.pi * (k * 1.7 + 0.3) * t + 0.1 * k)
    truth += 0.04 * np.cos(2 * np.pi * (40 * 1.7 + 0.3 + 0.05) * t)          # a +1 sideband tooth
    x += truth
    if burst:
        w = (t >= 100) & (t < 104)
        x[w] += 1e3 * rng.standard_normal(w.sum())                            # hard-edged, inside the window
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=masks), truth


def test_recovers_teeth_and_sideband():
    seg, truth = _synthetic()
    comp = COMPONENT(_settings())
    state = comp.fit(seg)
    main, sb = state.combs
    amps = dict(zip(main.k, main.amp))
    for k, amp in ((12, 0.08), (40, 0.05), (101, 0.03)):
        assert abs(abs(amps[k]) - amp) < 4 * np.sqrt(2 / seg.n) + 0.05 * amp
    assert 40 in sb.k
    tpl = comp.template(state, seg)
    assert tpl.shape == (seg.n,) and tpl.dtype == np.float64
    assert np.mean((tpl - truth) ** 2) < 0.1 * np.mean(truth ** 2)


def test_protected_window_does_not_change_the_fit():
    mask = (Interval(1e9 + 100, 1e9 + 104),)
    comp = COMPONENT(_settings())
    s0 = comp.fit(_synthetic(masks=mask)[0])
    s1 = comp.fit(_synthetic(burst=True, masks=mask)[0])
    for a, b in zip(s0.combs, s1.combs):
        assert np.array_equal(a.k, b.k) and np.array_equal(a.amp, b.amp)


def test_registry_shape():
    assert COMPONENT is CombComponent
    assert CombComponent.kind == "noise"
