import functools
import warnings

import numpy as np
import pytest
from numpy.polynomial import legendre

from overtone.core import Event, Interval, Segment
from overtone.core.component import Footprint
from overtone.core.registry import get
from overtone.models.response.model import COMPONENT, ResponseComponent, ResponseState

FS, T = 4096, 512
N = FS * T
GPS = 1e9 + 300.0                 # merger time; segment starts at 1e9
LINES = (499.60, 503.11, 1012.25, 1014.73, 1017.81)     # the L1 reference lines (global constraints)
# line amplitudes in units of the white-noise sigma: A/sigma ~ 4 gives a relative in-phase noise per line of
# ~0.13 % at 16 s, as measured for the real L1 violins (0.053 % for the mean of 6, gain-track report §1)
AMPS = (5.0, 4.0, 4.5, 3.5, 5.0)
OFFSETS = (0.003, -0.002, 0.004, -0.004, 0.001)        # true line frequency - nominal (refined within ±0.01 Hz)
G_RMS = 0.005
G_BAND = (0.005, 0.1)             # Hz; below the L1 low-pass of 0.12 Hz
K = 6                             # envelope_order


def _g_true(seed):
    rng = np.random.default_rng(1000 + seed)
    nu = np.fft.rfftfreq(N, 1 / FS)
    G = np.where((nu >= G_BAND[0]) & (nu <= G_BAND[1]),
                 rng.standard_normal(len(nu)) + 1j * rng.standard_normal(len(nu)), 0)
    g = np.fft.irfft(G, N)
    return g * G_RMS / g.std()


@functools.lru_cache(maxsize=None)
def _data(seed, present=LINES):
    """White noise + the given lines, each modulated by (1 + g_true); 499.60 Hz has a weaker neighbour 0.07 Hz
    away (also modulated), as in the real L1 data."""
    rng = np.random.default_rng(seed)
    t = np.arange(N) / FS
    g = _g_true(seed)
    x = rng.standard_normal(N)
    for f, a, d in zip(LINES, AMPS, OFFSETS):
        if f in present:
            x += a * (1 + g) * np.cos(2 * np.pi * (f + d) * t + rng.uniform(0, 2 * np.pi))
    if 499.60 in present:
        x += 1.5 * (1 + g) * np.cos(2 * np.pi * (499.60 + 0.0708) * t + 1.0)
    x.setflags(write=False)
    return x, g


def _event(x, windows=((GPS - 4, GPS + 1),)):
    seg = Segment(np.array(x), FS, 1e9, "L1", "synthetic",
                  masks=tuple(Interval(a, b) for a, b in windows))
    return Event("synthetic", GPS, {"L1": seg})


def _fit(x, settings=None, windows=((GPS - 4, GPS + 1),), quiet=True):
    comp = COMPONENT(settings)
    with warnings.catch_warnings():
        if quiet:
            warnings.simplefilter("ignore")
        return comp.fit_event(_event(x, windows))["L1"]


def _noise_bound(amps, fc):
    """rms error bound of g on measured samples, derived from the line SNR.

    Per line, m = Re[z/env] - 1 carries white noise of two-sided PSD 2 sigma^2 / (fs A^2) (the in-phase half of
    the complex baseband noise 4 sigma^2/fs, divided by A^2). The mean over L lines has PSD sum_i S_i / L^2.
    The low-pass is flat to fc with a cos^2 taper to 1.5 fc, so int H^2 over both sides = 2 * 1.1875 fc.
    Expected noise rms = sqrt(S_g * 2.375 fc) (~0.12 % here). Other terms are much smaller: the modulated
    neighbour (~0.03 %), the quadratic term g * P_K g (< 0.003 %). The bound is twice the noise rms.
    """
    s = sum(2.0 / (FS * a ** 2) for a in amps) / len(amps) ** 2
    return 2.0 * np.sqrt(s * 2.375 * fc)


def _check_recovery(st, g_true, amps):
    m = st.measured
    gt = g_true[(st.t * FS).round().astype(int)]
    # the estimator measures g relative to each line's own Legendre-K envelope, so the part of g_true that a
    # Legendre-K polynomial explains over the segment is unobservable: compare with g_true minus that part
    u = 2 * st.t / T - 1
    V = legendre.legvander(u, K)
    ref = gt - V @ np.linalg.lstsq(V[m], gt[m], rcond=None)[0]
    err = st.g[m] - ref[m]
    assert np.corrcoef(st.g[m], ref[m])[0, 1] > 0.9
    assert np.sqrt(np.mean(err ** 2)) < _noise_bound(amps, st.lowpass_hz)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recovers_injected_gain(seed):
    x, g = _data(seed)
    st = _fit(x)
    assert isinstance(st, ResponseState)
    assert len(st.lines) == 5
    assert np.allclose(sorted(st.lines), np.array(LINES) + np.array(OFFSETS), atol=5e-4)
    assert st.lowpass_hz == 0.12 and np.allclose(np.diff(st.t), 1.0)
    _check_recovery(st, g, AMPS)
    # in-painted samples cover the protected window; g_merger is g there and its error the in-paint rms
    assert not st.measured[(st.t > GPS - 1e9 - 4) & (st.t < GPS - 1e9 + 1)].any()
    assert st.g_merger == pytest.approx(np.interp(GPS - 1e9, st.t, st.g))
    assert st.g_merger_err == st.inpaint_rms and 0 < st.inpaint_rms < 3 * G_RMS


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_protected_window_bit_identical(seed):
    x, _ = _data(seed)
    win = (GPS - 3, GPS + 2)                       # 5 s
    burst = np.array(x)
    i0, i1 = int((win[0] - 1e9) * FS), int((win[1] - 1e9) * FS)
    burst[i0:i1] *= 1000.0                         # hard-edged
    a, b = _fit(x, windows=(win,)), _fit(burst, windows=(win,))
    np.testing.assert_array_equal(a.g, b.g)
    for name in ("t", "g", "measured"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.lines == b.lines
    for name in ("inpaint_rms", "g_merger", "g_merger_err", "lowpass_hz"):
        assert getattr(a, name) == getattr(b, name)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("windows", [((GPS - 20, GPS + 10),), ((1e9 + T - 50, 1e9 + T - 20),)],
                         ids=["middle-30s", "near-end-30s"])
def test_long_window_finite(seed, windows):
    x, _ = _data(seed)
    st = _fit(x, windows=windows)
    for v in (st.t, st.g, st.inpaint_rms, st.g_merger, st.g_merger_err, st.lowpass_hz):
        assert np.all(np.isfinite(v))
    a, b = windows[0][0] - 1e9, windows[0][1] - 1e9
    assert not st.measured[(st.t >= a) & (st.t <= b)].any()
    assert st.measured.sum() > 0.7 * len(st.t)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_selects_strong_lines_per_event(seed):
    x, _ = _data(seed)
    absent = (700.30, 1490.20)
    settings = {"reference_lines": {"L1": (absent[0], *LINES[:3], absent[1])},
                "candidate_lines": {"L1": LINES[3:]}}
    st = _fit(x, settings)
    assert np.allclose(sorted(st.lines), np.array(LINES) + np.array(OFFSETS), atol=5e-4)
    # with n_reference = 3 the three strongest (by peak SNR: amplitudes 5, 5, 4.5) are kept
    st3 = _fit(x, {**settings, "n_reference": 3})
    strongest = np.array([LINES[i] + OFFSETS[i] for i in (0, 2, 4)])
    assert np.allclose(sorted(st3.lines), strongest, atol=5e-4)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_missing_reference_line(seed):
    present = LINES[:2] + LINES[3:]                # 1012.25 Hz absent
    x, g = _data(seed, present)
    with pytest.warns(UserWarning, match="1012.25"):
        st = _fit(x, quiet=False)
    assert len(st.lines) == 4 and all(abs(f - 1012.25) > 0.01 for f in st.lines)
    _check_recovery(st, g, AMPS[:2] + AMPS[3:])


def test_all_reference_lines_missing():
    x, _ = _data(0, ())
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        st = _fit(x, quiet=False)
    assert len(rec) == 1 and "no usable" in str(rec[0].message)
    assert st.lines == () and np.all(st.g == 0) and np.isnan(st.inpaint_rms)
    assert st.g_merger == 0.0 and np.isnan(st.g_merger_err)


def test_fixed_per_run():
    x, _ = _data(0)
    comp = COMPONENT()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = comp.fit_event(_event(x))
    assert comp.fit_event(_event(np.zeros(N) + 1.0), previous=first) is first
    assert comp.fit(_event(x).segments["L1"], previous=first["L1"]) is first["L1"]


def test_template_zero_and_metadata():
    x, _ = _data(0)
    seg = _event(x).segments["L1"]
    comp = COMPONENT()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = comp.fit(seg)
    tpl = comp.template(st, seg)
    assert tpl.shape == (seg.n,) and tpl.dtype == np.float64 and not tpl.any()
    assert comp.footprint("L1") == Footprint(bands=())
    assert (comp.name, comp.version, comp.kind, comp.requires) == ("response", "1.0", "noise", ())
    assert get("response") is ResponseComponent
