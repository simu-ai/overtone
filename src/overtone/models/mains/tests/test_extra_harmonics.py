"""Template-only mains harmonics (n >= 4) on the tracked phase."""
import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from overtone.core import Interval, Segment
from overtone.models.mains.model import MainsComponent
from overtone.models.mains.tracker import state_space
from overtone.models.mains.witness import line_excess

FS, T = 2048, 128


LINES = {1: (3.0, 0.4), 2: (0.2, -1.0), 3: (0.8, 2.0), 5: (0.3, 0.7), 7: (0.1, -2.0)}
SEEDS = (0, 1, 2)


def _synthetic(seed=2, tooth=0.0, burst=None, masks=(), lines=None, T=T):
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
    for n, (a, th) in (lines or LINES).items():
        x += a * np.cos(n * (2 * np.pi * 60 * t + phi) + th)
    x += tooth * np.cos(2 * np.pi * 240.0 * t + 1.1)          # a fixed comb tooth exactly at 4 x 60 Hz
    if burst is not None:
        w = (t >= burst[0]) & (t < burst[1])
        x[w] += 300 * np.cos(2 * np.pi * 300.5 * t[w])
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=masks), t


@pytest.mark.parametrize("seed", SEEDS)
def test_extra_harmonics_removed(seed):
    seg, _ = _synthetic(seed)
    comp = MainsComponent()
    st = comp.fit(seg)
    kept = {h.n for h in st.params["extra"]}
    assert {5, 7} <= kept
    res = seg.data - comp.template(st, seg)
    k = slice(4 * FS, -4 * FS)
    assert line_excess(seg.data[k], FS, 300.0) > 20
    assert line_excess(res[k], FS, 300.0) < 1.5


@pytest.mark.parametrize("seed", SEEDS)
def test_comb_tooth_stays_in_residual(seed):
    seg, t = _synthetic(seed, tooth=0.3)
    comp = MainsComponent()
    st = comp.fit(seg)
    res = seg.data - comp.template(st, seg)
    k = slice(4 * FS, -4 * FS)
    assert line_excess(res[k], FS, 240.0) > 0.8 * line_excess(seg.data[k], FS, 240.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_comb_tooth_beside_real_line_not_absorbed(seed):
    """A real n=4 mains line and a fixed 240 Hz tooth together: the joint fit must split them."""
    lines = {**LINES, 4: (0.3, 0.5)}
    seg, t = _synthetic(seed, tooth=0.3, lines=lines)
    seg4, _ = _synthetic(seed, lines=lines)
    seg0, _ = _synthetic(seed, lines={**lines, 4: (0.0, 0.5)})
    line4 = seg4.data - seg0.data                         # noise-free true n=4 line (same rng)
    comp = MainsComponent()
    st = comp.fit(seg)
    h4 = [h for h in st.params["extra"] if h.n == 4]
    assert 4 in {h.n for h in st.params["extra"]}
    assert abs(h4[0].fixed_amp - 0.3) < 0.05              # full cosine amplitude of the tooth
    k = slice(4 * FS, -4 * FS)
    sos = butter(4, [237, 243], "bandpass", fs=FS, output="sos")
    err = sosfiltfilt(sos, comp.template(st, seg))[k] - line4[k]
    tooth = 0.3 * np.cos(2 * np.pi * 240.0 * t + 1.1)[k]
    assert abs(np.dot(err, tooth) / np.dot(tooth, tooth)) < 0.05


@pytest.mark.parametrize("seed", SEEDS)
def test_extra_ignores_protected_samples(seed):
    mask = (Interval(1e9 + 60, 1e9 + 64),)
    clean, _ = _synthetic(seed, masks=mask)
    burst, _ = _synthetic(seed, burst=(60, 64), masks=mask)
    comp = MainsComponent()
    a, b = comp.fit(clean), comp.fit(burst)
    assert [h.n for h in a.params["extra"]] == [h.n for h in b.params["extra"]]
    np.testing.assert_array_equal(comp.template(b, burst), comp.template(a, clean))


@pytest.mark.parametrize("seed", SEEDS)
def test_long_gap_no_extra_power_from_phase_uncertainty(seed):
    """Inside a long protected window the n-fold amplified phase error must not add power at a high harmonic."""
    lines = {**LINES, 12: (2.0, 0.3), 16: (2.0, -0.5)}
    mask = (Interval(1e9 + 60, 1e9 + 92),)
    seg, t = _synthetic(seed, lines=lines, masks=mask)
    comp, plain = MainsComponent(), MainsComponent({"extra_harmonics": ()})
    st = comp.fit(seg)
    # (for some seeds the 32 s window makes the fit drop 12 and 16 altogether; the bound then holds trivially)
    gap = (t >= 60) & (t < 92)
    sos = butter(4, [957, 963], "bandpass", fs=FS, output="sos")
    r1 = sosfiltfilt(sos, seg.data - comp.template(st, seg))[gap]
    r0 = sosfiltfilt(sos, seg.data - plain.template(plain.fit(seg), seg))[gap]
    # without the shrinkage this ratio is 2.2-2.4; the 10% is the template left near the window edges
    assert np.mean(r1 ** 2) <= 1.15 * np.mean(r0 ** 2)


def test_short_segment_dedups_spline_bases():
    seg, _ = _synthetic(0, T=16)
    st = MainsComponent().fit(seg)
    for h in st.params["extra"]:
        assert h.knot_spacing is None or h.knot_spacing <= 16 / 2 * 1.5


def test_footprint_respects_nyquist():
    comp = MainsComponent()
    assert max(hi for _, hi in comp.footprint("H1").bands) == 1201.0
    assert max(hi for _, hi in comp.footprint("H1", fs=1024).bands) < 512
