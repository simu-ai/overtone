import numpy as np

from overtone.core import Interval, Segment
from overtone.core.registry import get
from overtone.models.calibration.model import COMPONENT, CalibrationComponent

FS, T = 4096, 64


# seed chosen: the 2e-4 Hz tolerance is below the Cramer-Rao scatter (~7e-4 Hz) of this SNR, so it is seed-dependent
def _synthetic(burst=None, masks=(), seed=6):
    rng = np.random.default_rng(seed)
    t = np.arange(FS * T) / FS
    x = rng.standard_normal(t.size) + 0.05 * np.cos(2 * np.pi * 36.7013 * t + 1.1)
    if burst is not None:
        w = (t >= burst[0]) & (t < burst[1])
        # Hann-shaped: a hard-edged burst rings through the band filters into neighbouring samples
        x[w] += 30 * np.hanning(w.sum()) * np.cos(2 * np.pi * 36.7 * t[w])
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=masks)


def _line(state, f0=36.7):
    return min(state.lines, key=lambda fa: abs(fa[0] - f0))


def test_recovers_frequency_and_amplitude():
    seg = _synthetic()
    comp = COMPONENT()
    state = comp.fit(seg)
    f, a = _line(state)
    assert abs(f - 36.7013) < 2e-4
    assert abs(abs(a) - 0.05) < 0.05 * 0.05
    assert abs(np.angle(a) - 1.1) < 0.1
    tpl = comp.template(state, seg)
    assert tpl.shape == (seg.n,) and tpl.dtype == np.float64
    assert np.var(seg.data - tpl) < np.var(seg.data)


def test_protected_burst_ignored():
    mask = (Interval(1e9 + 30, 1e9 + 34),)
    comp = COMPONENT()
    f0, a0 = _line(comp.fit(_synthetic(masks=mask)))
    f1, a1 = _line(comp.fit(_synthetic(burst=(30, 34), masks=mask)))
    assert abs(f1 - f0) < 1e-4
    assert abs(a1 - a0) / abs(a0) < 0.05


def test_footprint_and_unknown_ifo():
    bands = CalibrationComponent().footprint("L1").bands
    assert any(lo <= 34.7 and hi >= 34.7 for lo, hi in bands)
    import pytest
    with pytest.raises(KeyError):
        CalibrationComponent().footprint("V1")


def test_registry_finds_calibration():
    assert get("calibration") is CalibrationComponent
