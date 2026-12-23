import numpy as np
import pytest

from overtone.core import Interval, Segment
from overtone.core.registry import get
from overtone.models.calibration.model import COMPONENT, CalibrationComponent

FS, T = 4096, 64


def _synthetic(burst=None, masks=(), seed=0, noise=1.0):
    rng = np.random.default_rng(seed)
    t = np.arange(FS * T) / FS
    x = noise * rng.standard_normal(t.size) + 0.05 * np.cos(2 * np.pi * 36.7013 * t + 1.1)
    if burst is not None:
        w = (t >= burst[0]) & (t < burst[1])
        # Hann-shaped: a hard-edged burst rings through the band filters into neighbouring samples
        x[w] += 30 * np.hanning(w.sum()) * np.cos(2 * np.pi * 36.7 * t[w])
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=masks)


def _line(state, f0=36.7):
    return min(state.lines, key=lambda fa: abs(fa[0] - f0))


@pytest.mark.parametrize("seed", range(5))
def test_recovers_frequency_and_amplitude(seed):
    seg = _synthetic(seed=seed)
    comp = COMPONENT()
    state = comp.fit(seg)
    f, a = _line(state)
    # Cramer-Rao bound for the frequency of a REAL sinusoid in white noise:
    # sigma_f = sqrt(24) sigma fs / (2 pi A N^1.5)  (sqrt(12) holds for a complex one). Seed 1 is a ~3.2 sigma draw,
    # so the tolerance is 4 sigma; the measured scatter over 12 seeds is 5.3e-4 Hz, matching the bound.
    crb = np.sqrt(24) * 1.0 * FS / (2 * np.pi * 0.05 * seg.n ** 1.5)
    assert abs(f - 36.7013) < 4 * crb
    # amplitude error per quadrature is sigma sqrt(2/N) (~5.6% of A here, so 5% is under 1 sigma): allow 3 sigma. The phase is referenced to t=0, the
    # edge of the segment, where it is correlated with the frequency error and has ~2x the variance of the centre.
    sig_a = np.sqrt(2 / seg.n)
    assert abs(abs(a) - 0.05) < 3 * sig_a
    assert abs(np.angle(a) - 1.1) < 4 * 2 * sig_a / 0.05
    tpl = comp.template(state, seg)
    assert tpl.shape == (seg.n,) and tpl.dtype == np.float64
    assert np.var(seg.data - tpl) < np.var(seg.data)


def test_noise_free_is_exact():
    f, a = _line(COMPONENT().fit(_synthetic(noise=0.0)))
    assert abs(f - 36.7013) < 1e-5
    assert abs(abs(a) / 0.05 - 1) < 0.01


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
    with pytest.raises(KeyError):
        CalibrationComponent().footprint("V1")


def test_registry_finds_calibration():
    assert get("calibration") is CalibrationComponent
