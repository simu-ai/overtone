import functools

import numpy as np
import pytest

from overtone.core import Interval, Segment
from overtone.core.registry import get
from overtone.dsp import baseband, line_excess
from overtone.models.calibration.model import COMPONENT, CalibrationComponent, CalibrationLine, CalibrationState
from overtone.models.response.model import ResponseState

FS, T = 4096, 64


def _synthetic(burst=None, masks=(), seed=0, noise=1.0, ifo="H1", lines=((36.7013, 0.05, 1.1),)):
    rng = np.random.default_rng(seed)
    t = np.arange(FS * T) / FS
    x = noise * rng.standard_normal(t.size)
    for f, a, ph in lines:
        x += a * np.cos(2 * np.pi * f * t + ph)
    if burst is not None:
        w = (t >= burst[0]) & (t < burst[1])
        # Hann-shaped: a hard-edged burst rings through the band filters into neighbouring samples
        x[w] += 30 * np.hanning(w.sum()) * np.cos(2 * np.pi * 36.7 * t[w])
    return Segment(x, FS, 1e9, ifo, "synthetic", masks=masks)


def _line(state, f0=36.7):
    return min(state.lines, key=lambda ln: abs(ln.frequency - f0))


def _crb(amp, n):
    # Cramer-Rao bound for the frequency of a REAL sinusoid in white noise (sigma = 1):
    # sigma_f = sqrt(24) sigma fs / (2 pi A N^1.5)  (sqrt(12) holds for a complex one).
    return np.sqrt(24) * 1.0 * FS / (2 * np.pi * amp * n ** 1.5)


@pytest.mark.parametrize("seed", range(5))
def test_recovers_frequency_and_amplitude(seed):
    seg = _synthetic(seed=seed)
    comp = COMPONENT()
    state = comp.fit(seg)
    ln = _line(state)
    f, a = ln.frequency, ln.amplitude
    # Seed 1 is a ~3.2 sigma draw, so the tolerance is 4 sigma; the measured scatter over 12 seeds is 5.3e-4 Hz,
    # matching the bound.
    assert abs(f - 36.7013) < 4 * _crb(0.05, seg.n)
    # amplitude error per quadrature is sigma sqrt(2/N) (~5.6% of A here, so 5% is under 1 sigma): allow 3 sigma. The phase is referenced to t=0, the
    # edge of the segment, where it is correlated with the frequency error and has ~2x the variance of the centre.
    sig_a = np.sqrt(2 / seg.n)
    assert abs(abs(a) - 0.05) < 3 * sig_a
    assert abs(np.angle(a) - 1.1) < 4 * 2 * sig_a / 0.05
    assert ln.coupling == 0j and ln.gate is None
    assert state.gain_t is None and state.gain_g is None
    tpl = comp.template(state, seg)
    assert tpl.shape == (seg.n,) and tpl.dtype == np.float64
    assert np.var(seg.data - tpl) < np.var(seg.data)


def test_noise_free_is_exact():
    ln = _line(COMPONENT().fit(_synthetic(noise=0.0)))
    assert abs(ln.frequency - 36.7013) < 1e-5
    assert abs(abs(ln.amplitude) / 0.05 - 1) < 0.01


def test_protected_burst_ignored():
    mask = (Interval(1e9 + 30, 1e9 + 34),)
    comp = COMPONENT()
    l0 = _line(comp.fit(_synthetic(masks=mask)))
    l1 = _line(comp.fit(_synthetic(burst=(30, 34), masks=mask)))
    assert abs(l1.frequency - l0.frequency) < 1e-4
    assert abs(l1.amplitude - l0.amplitude) / abs(l0.amplitude) < 0.05


def test_footprint_and_unknown_ifo():
    bands = CalibrationComponent().footprint("L1").bands
    assert any(lo <= 34.7 and hi >= 34.7 for lo, hi in bands)
    assert any(lo <= 33.7 and hi >= 33.7 for lo, hi in bands)
    with pytest.raises(KeyError):
        CalibrationComponent().footprint("V1")


def test_registry_finds_calibration():
    assert get("calibration") is CalibrationComponent


def test_version_and_requires():
    assert CalibrationComponent.version == "1.2"
    assert CalibrationComponent().requires == ("response",)
    assert CalibrationComponent({"gain_aware": False}).requires == ()
    assert "gain_aware=False" in CalibrationComponent.requires_help


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("ifo,f0", [("H1", 37.3), ("L1", 33.7)])
def test_new_lines_fitted(ifo, f0, seed):
    true_f = f0 + 0.0013
    seg = _synthetic(seed=seed, ifo=ifo, lines=((true_f, 0.05, 0.4),))
    assert f0 in CalibrationComponent.default_settings()["frequencies"][ifo]
    ln = _line(COMPONENT().fit(seg), f0)
    assert abs(ln.frequency - true_f) < 4 * _crb(0.05, seg.n)     # the existing tolerance (4 sigma of the CRB)
    assert abs(abs(ln.amplitude) - 0.05) < 3 * np.sqrt(2 / seg.n)


# ---------------------------------------------------------------- v1.0 reference: kept verbatim for the c = 0 path

def _fit_v10(segment, frequencies, h=0.02, w=1.0):
    """The calibration v1.0 fit (commit 564be31), verbatim apart from taking the frequencies as an argument."""
    ok = segment.fit_mask()
    t_all = segment.times
    t = t_all[ok]
    data = np.where(ok, segment.data, 0.0)
    edge = 0.05 * segment.duration
    step = max(1, int(segment.fs // (4 * w)))
    td, okd = t_all[::step], ok[::step]
    lines = []
    for f0 in frequencies:
        z = baseband(data, segment.fs, f0, 2 * w)
        x = np.real(z * np.exp(2j * np.pi * f0 * t_all))[ok]
        grid = f0 + np.linspace(-h, h, 401)
        zd = z[::step][okd]
        power = np.abs(np.exp(-2j * np.pi * np.outer(grid - f0, td[okd])) @ zd)
        i = int(np.argmax(power))
        f = grid[i]
        if 0 < i < len(grid) - 1:
            a, b, c = power[i - 1:i + 2]
            denom = a - 2 * b + c
            if denom < 0:
                f += 0.5 * (a - c) / denom * (grid[1] - grid[0])
        basis = np.c_[np.cos(2 * np.pi * f * t), -np.sin(2 * np.pi * f * t)]
        k = (t >= edge) & (t <= segment.duration - edge)
        sol, *_ = np.linalg.lstsq(basis[k], x[k], rcond=None)
        lines.append((float(f), complex(sol[0], sol[1])))
    return lines


def _template_v10(lines, segment):
    t = segment.times
    out = np.zeros(segment.n)
    for f, a in lines:
        out += np.real(a * np.exp(2j * np.pi * f * t))
    return out


@pytest.mark.parametrize("ifo", ["H1", "L1"])
def test_without_context_matches_v10(ifo):
    v10 = {"H1": (35.9, 36.7, 331.9, 1083.7), "L1": (34.7, 35.3, 331.3, 1083.1)}[ifo]
    lines = tuple((f + 0.001, 0.05, 0.3 * i) for i, f in enumerate(v10))
    seg = _synthetic(ifo=ifo, lines=lines, masks=(Interval(1e9 + 30, 1e9 + 32),))
    ref = _fit_v10(seg, v10)
    comp = COMPONENT({"frequencies": {ifo: v10}})
    state = comp.fit(seg, context=None)
    assert [(ln.frequency, ln.amplitude) for ln in state.lines] == ref
    np.testing.assert_array_equal(comp.template(state, seg), _template_v10(ref, seg))
    # the default component (with the new line) gives the same four lines
    default = COMPONENT()
    full = default.fit(seg)
    nominal = default.settings["frequencies"][ifo]
    assert [(ln.frequency, ln.amplitude) for f0, ln in zip(nominal, full.lines) if f0 in v10] == ref


# ---------------------------------------------------------------- gain-aware lines

FS_G, T_G = 2048, 3840          # the gate needs >= 2400 s for a 0.016 Hz g (it refuses ~20 % of 1200 s segments)
F_G = 331.9
A_G = 2.0                       # line amplitude in units of the white-noise sigma
G_RMS = 0.01
G_BAND = (0.003, 0.012)         # Hz; inside the 0.016 Hz pass band of the coupling fit, so g_lp = g_true
WINDOW = (1900.0, 1905.0)       # protected window, s from segment start
# c error: the in-phase noise of z/A has two-sided PSD 2 sigma^2 / (fs A^2) (white noise); least squares on g
# over T gives var(Re c) = 2 sigma^2 / (fs A^2 T g_rms^2) = 2 / (2048 * 4 * 3840 * 1e-4), sigma_c = 0.011 per
# component for a one-parameter fit. The gate's c comes from a joint fit with a Legendre-2 envelope b(t) on the g
# columns (c = <a, b>/<a, a>), which is noisier: measured |c - 1| over seeds 0-4 is 0.006-0.06 (scatter ~0.03 per
# component). |c - 1| < 0.2 is still > 6 sigma of that scatter.
C_TOL = 0.2


def _g_true(seed, t):
    rng = np.random.default_rng(1000 + seed)
    f = rng.uniform(*G_BAND, 30)
    ph = rng.uniform(0, 2 * np.pi, 30)
    amp = rng.standard_normal(30)
    g = np.zeros(len(t))
    for fi, pi, ai in zip(f, ph, amp):
        g += ai * np.cos(2 * np.pi * fi * t + pi)
    norm = np.sqrt(np.sum(amp ** 2) / 2)          # rms of the sum of the 30 cosines
    return g * G_RMS / norm


@functools.lru_cache(maxsize=None)
def _gain_data(seed, modulated=True):
    rng = np.random.default_rng(seed)
    t = np.arange(FS_G * T_G) / FS_G
    g = _g_true(seed, t) if modulated else 0.0
    x = rng.standard_normal(t.size) + A_G * (1 + g) * np.cos(2 * np.pi * (F_G + 0.0007) * t + 0.8)
    x.setflags(write=False)
    return x


def _gain_segment(seed, modulated=True, burst=False):
    x = np.array(_gain_data(seed, modulated))
    if burst:
        w = slice(int((WINDOW[0] + 1) * FS_G), int((WINDOW[0] + 3) * FS_G))
        x[w] += 1000.0          # hard-edged burst inside the protected window
    return Segment(x, FS_G, 1e9, "H1", "synthetic", masks=(Interval(1e9 + WINDOW[0], 1e9 + WINDOW[1]),))


def _response(seed):
    """A stub response state carrying g_true on a 1 s grid (as the response component's g)."""
    t = np.arange(T_G, dtype=float)
    g = _g_true(seed, t)
    return ResponseState(t=t, g=g, measured=np.ones(len(t), bool), lines=(), inpaint_rms=float("nan"),
                         g_merger=0.0, g_merger_err=float("nan"), lowpass_hz=0.03)


def _gain_comp():
    return COMPONENT({"frequencies": {"H1": (F_G,)}})


@pytest.mark.parametrize("seed", range(3))
def test_gain_modulated_line(seed):
    seg = _gain_segment(seed)
    comp = _gain_comp()
    state = comp.fit(seg, context={"response": _response(seed)})
    ln = state.lines[0]
    assert ln.gate is not None and ln.gate.passed, ln.gate
    assert abs(ln.coupling - 1) < C_TOL
    assert state.gain_t is not None and state.gain_g is not None
    plain = comp.fit(seg)                     # the c = 0 model
    assert plain.lines[0].coupling == 0j
    # residual power within +-0.05 Hz of the line, relative to the local floor (1 = no line left). Without c the
    # modulation sidebands carry A^2 g_rms^2 / 2 = 2e-4, about twice the noise in that band (2/fs * 0.1 Hz).
    ex_c = line_excess(seg.data - comp.template(state, seg), FS_G, F_G, half=0.05, fftlength=64.0)
    ex_0 = line_excess(seg.data - comp.template(plain, seg), FS_G, F_G, half=0.05, fftlength=64.0)
    assert ex_c < ex_0


def test_unmodulated_line_gets_zero_coupling():
    # Under H0 the gate passes with probability <= alpha = 0.05 per seed (the shift null is calibrated, Task 2).
    # Over 3 seeds, P(>= 2 false passes) = 3 * 0.05^2 * 0.95 + 0.05^3 = 0.007, so at most one pass is allowed;
    # every line that fails the gate must carry exactly c = 0.
    passes = 0
    for seed in range(3):
        state = _gain_comp().fit(_gain_segment(seed, modulated=False), context={"response": _response(seed)})
        ln = state.lines[0]
        assert ln.gate is not None
        if ln.gate.passed:
            passes += 1
            assert ln.coupling == ln.gate.coupling
        else:
            assert ln.coupling == 0j
    assert passes <= 1


@pytest.mark.parametrize("with_context", [False, True])
def test_protected_window_bit_identical(with_context):
    comp = _gain_comp()
    ctx = {"response": _response(0)} if with_context else None
    clean, dirty = _gain_segment(0), _gain_segment(0, burst=True)
    s0 = comp.fit(clean, context=ctx)
    s1 = comp.fit(dirty, context=ctx)
    if with_context:
        assert s0.lines[0].gate.passed          # the modulated path is actually exercised
    np.testing.assert_array_equal(comp.template(s0, clean), comp.template(s1, dirty))


def test_template_holds_g_constant_outside_its_grid():
    seg = _synthetic(noise=0.0)
    t = np.arange(10.0, 50.0)
    g = 0.1 * np.sin(2 * np.pi * t / 40)
    state = CalibrationState([CalibrationLine(36.7, 0.05 + 0j, 1.0 + 0j)], gain_t=t, gain_g=g)
    tpl = CalibrationComponent().template(state, seg)
    ts = seg.times
    carrier = np.real(0.05 * np.exp(2j * np.pi * 36.7 * ts))
    before, after = ts < 10.0, ts > 49.0
    np.testing.assert_allclose(tpl[before], (1 + g[0]) * carrier[before], atol=1e-12)
    np.testing.assert_allclose(tpl[after], (1 + g[-1]) * carrier[after], atol=1e-12)


def test_old_tuple_lines_load():
    seg = _synthetic(noise=0.0)
    new = CalibrationComponent().template(CalibrationState([CalibrationLine(36.7, 0.05 + 0.02j)]), seg)
    old = CalibrationComponent().template(CalibrationState([(36.7, 0.05 + 0.02j)]), seg)
    np.testing.assert_array_equal(old, new)


def test_gate_ignores_unmeasured_stretch():
    # A wrong g in a stretch flagged unmeasured must not reach the gate. The wrong g is a smooth 100 s bump of
    # 10 x g_rms (it survives the 0.016 Hz low-pass and does not leak out of the stretch). Control: with the stretch
    # flagged measured the bump moves c by > 0.05; flagged unmeasured, c is unchanged to < 0.05 (the tolerance
    # covers the bump's small low-pass leakage past the stretch edges).
    seg = _gain_segment(0)
    comp = _gain_comp()

    def coupling(measured, bump):
        resp = _response(0)
        resp.measured[1000:1100] = measured
        if bump:
            resp.g[1000:1100] += 10 * G_RMS * np.hanning(100)
        st = comp.fit(seg, context={"response": resp})
        assert st.lines[0].gate.passed
        return st.lines[0].coupling

    base = coupling(False, False)
    assert abs(coupling(False, True) - base) < 0.05
    assert abs(coupling(True, True) - coupling(True, False)) > 0.05
