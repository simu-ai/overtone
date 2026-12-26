import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import numpy as np
import pytest
from pycbc.filter import sigma
from pycbc.types import FrequencySeries, TimeSeries
from pycbc.waveform import get_td_waveform

from overtone.core import Event, Interval, Segment
from overtone.models.signal.model import COMPONENT, SignalComponent

pytestmark = pytest.mark.slow

FS, T, NOISE = 2048, 64, 1e-21
GPS = 1126259462.4
T0 = GPS - T / 2
SNR = {"H1": 20.0, "L1": 15.0}
DELAY = {"H1": 0.0, "L1": 0.007}     # L1 merger 7 ms after H1
SIGN = {"H1": 1.0, "L1": -1.0}
# v1.2 mass-grid behaviour, non-spinning: with spins, mass ratio and spin trade off (36+34 at chi -0.1 fits the
# 36+36 chi 0 injection as well at SNR 25), so the exact-mass assertions below need the spin search off
COARSE = {"mass_grid": ((32, 40, 2.0), (32, 40, 2.0)), "spin_grid": None}


def _waveform():
    hp, _ = get_td_waveform(approximant="IMRPhenomD", mass1=36, mass2=36, delta_t=1 / FS, f_lower=20.0)
    # optimal SNR in white noise of std NOISE: one-sided PSD 2 NOISE^2 / FS
    n = T * FS
    hp_full = hp.copy()
    hp_full.resize(n)
    psd = FrequencySeries(np.full(n // 2 + 1, 2 * NOISE ** 2 / FS), delta_f=1 / T)
    return hp.numpy(), float(hp.start_time), sigma(hp_full, psd=psd, low_frequency_cutoff=20.0)


def _event(loudness=1.0):
    h, h_start, h_sigma = _waveform()
    rng = np.random.default_rng(1)
    segs, injected = {}, {}
    for ifo in ("H1", "L1"):
        x = np.zeros(T * FS)
        i0 = int(round((GPS + DELAY[ifo] + h_start - T0) * FS))
        x[i0:i0 + len(h)] = SIGN[ifo] * loudness * SNR[ifo] / h_sigma * h
        injected[ifo] = x
        segs[ifo] = Segment(NOISE * rng.standard_normal(T * FS) + x, FS, T0, ifo, "synthetic",
                            masks=(Interval(GPS - 4, GPS + 1),))
    return Event("synthetic", GPS, segs), injected


@pytest.fixture(scope="module")
def event():
    return _event()


@pytest.fixture(scope="module")
def fitted(event):
    comp = SignalComponent(COARSE)
    return comp, comp.fit_event(event[0])


def test_recovers_injection(fitted):
    _, states = fitted
    for ifo, st in states.items():
        # On the coarse 2 Msun grid, (38, 34) has the same total mass as (36, 36) and a chirp mass 0.2%
        # lower: at network SNR 25 their statistics differ by ~0.01, so noise picks either (it varies with
        # the seed). test_loud_injection_exact_masses checks the exact point wins once noise is negligible.
        assert (st.m1, st.m2) in {(36, 36), (38, 34)}
        assert abs(abs(st.snr) / SNR[ifo] - 1) < 0.10, (ifo, abs(st.snr))
    assert abs(states["H1"].t_peak - states["L1"].t_peak - (-0.007)) < 1e-3
    assert np.sign(np.real(states["H1"].snr * np.conj(states["L1"].snr))) == -1   # sign flip seen


def test_loud_injection_exact_masses():
    states = SignalComponent(COARSE).fit_event(_event(loudness=10.0)[0])
    for st in states.values():
        assert (st.m1, st.m2) == (36, 36)


def test_template_reconstructs_injection(fitted, event):
    comp, states = fitted
    ev, injected = event
    for ifo, seg in ev.segments.items():
        tpl = comp.template(states[ifo], seg)
        corr = np.dot(tpl, injected[ifo]) / (np.linalg.norm(tpl) * np.linalg.norm(injected[ifo]))
        assert corr > 0.9, (ifo, corr)


def test_masses_fixed_with_previous(fitted, event):
    comp, states = fitted
    previous = {ifo: _with_masses(st, 34, 34) for ifo, st in states.items()}
    again = comp.fit_event(event[0], previous)
    for ifo, st in again.items():
        assert (st.m1, st.m2) == (34, 34)
        assert st.psd is previous[ifo].psd          # PSD reused, not re-estimated


def test_template_length_and_finite(fitted, event):
    comp, states = fitted
    for ifo, seg in event[0].segments.items():
        tpl = comp.template(states[ifo], seg)
        assert tpl.shape == (seg.n,) and tpl.dtype == np.float64
        assert np.all(np.isfinite(tpl))


def test_template_clips_at_segment_edges(fitted, event):
    comp, states = fitted
    seg = event[0].segments["H1"]
    st = states["H1"]
    full = comp.template(st, seg)
    for shift in (-40.0, 40.0):                    # waveform runs past the start / end of the segment
        tpl = comp.template(_shifted(st, shift), seg)
        assert tpl.shape == (seg.n,) and np.all(np.isfinite(tpl))
        assert np.linalg.norm(tpl) < np.linalg.norm(full)


def test_fit_is_per_event(event):
    with pytest.raises(NotImplementedError, match="per event"):
        SignalComponent().fit(event[0].segments["H1"])
    assert COMPONENT is SignalComponent


def _with_masses(st, m1, m2):
    from dataclasses import replace
    return replace(st, m1=m1, m2=m2)


def _shifted(st, dt):
    from dataclasses import replace
    return replace(st, w_start=st.w_start + dt)


def test_joint_peak_outside_second_series_raises():
    # the second detector's SNR series starts 10 s after the reference: the reference peak (at 1 s) has no
    # counterpart within max_delay, so no valid index exists for it
    z_ref = np.zeros(4 * FS, complex)
    z_ref[FS] = 10.0
    z_other = np.ones(4 * FS, complex)
    snrs = {"H1": TimeSeries(z_ref, delta_t=1 / FS, epoch=0.0),
            "L1": TimeSeries(z_other, delta_t=1 / FS, epoch=10.0)}
    with pytest.raises(ValueError, match="outside the L1"):
        SignalComponent()._joint_peak(snrs)


def test_masses_roundtrip():
    from overtone.models.signal.model import _masses
    m1, m2 = _masses(30.0, 0.5)
    assert m2 == pytest.approx(0.5 * m1)
    assert (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 == pytest.approx(30.0)


def test_auto_mass_grid_finds_injection(event):
    # 36+36 injected (chirp mass 31.3): the chirp-mass / mass-ratio search lands within 3 % of it
    comp = SignalComponent({"mass_grid": "auto"})
    s = comp.fit_event(event[0])["H1"]
    mc = (s.m1 * s.m2) ** 0.6 / (s.m1 + s.m2) ** 0.2
    assert mc == pytest.approx(36 * 2 ** -0.2, rel=0.03)
    assert abs(s.chi) <= 0.15                       # non-spinning injection: the spin search stays near 0


def test_protect_window_scales_with_chirp_mass():
    from overtone.models.signal.model import AUTO_MC, SignalComponent, inband_duration, protect_window
    assert SignalComponent().settings["mass_grid"] == "auto"
    assert protect_window(30.8) == (-4.0, 1.0)                     # GW150914: 1.6 s from 15 Hz
    lo, hi = protect_window(9.78)                                  # GW151226: 10.6 s from 15 Hz
    assert hi == 1.0 and lo == pytest.approx(-(1.1 * inband_duration(9.78) + 0.5)) and -13 < lo < -11
    assert protect_window(None) == protect_window(AUTO_MC[0]) and protect_window(None)[0] < -50
    assert inband_duration(30.0, 20.0) < inband_duration(30.0, 15.0)


# --- v1.3: aligned spins ------------------------------------------------------------------------------------

SPIN_M, SPIN_CHI = (14.0, 9.0), 0.3
SPIN_DELAY = {"H1": 0.0011, "L1": 0.0}     # H1 1.1 ms after L1 (GW151226-like, the sign the v1.2 fit got wrong)


@pytest.fixture(scope="module")
def spinning():
    """A spinning, unequal-mass injection (14+9 Msun, chi1z = chi2z = 0.3), SNR 20 / 15, in white noise."""
    hp, _ = get_td_waveform(approximant="IMRPhenomD", mass1=SPIN_M[0], mass2=SPIN_M[1], spin1z=SPIN_CHI,
                            spin2z=SPIN_CHI, delta_t=1 / FS, f_lower=20.0)
    n = T * FS
    full = hp.copy()
    full.resize(n)
    psd = FrequencySeries(np.full(n // 2 + 1, 2 * NOISE ** 2 / FS), delta_f=1 / T)
    h, h_start, h_sigma = hp.numpy(), float(hp.start_time), sigma(full, psd=psd, low_frequency_cutoff=20.0)
    rng = np.random.default_rng(3)
    segs = {}
    for ifo in ("H1", "L1"):
        x = np.zeros(n)
        i0 = int(round((GPS + SPIN_DELAY[ifo] + h_start - T0) * FS))
        x[i0:i0 + len(h)] = SIGN[ifo] * SNR[ifo] / h_sigma * h
        segs[ifo] = Segment(NOISE * rng.standard_normal(n) + x, FS, T0, ifo, "synthetic",
                            masks=(Interval(GPS - 12, GPS + 1),))
    ev = Event("synthetic", GPS, segs)
    comp = SignalComponent()
    return comp, comp.fit_event(ev), ev


def test_spin_search_recovers_chi_and_delay_sign(spinning):
    from overtone.models.signal.model import chirp_mass
    _, states, _ = spinning
    h, l = states["H1"], states["L1"]
    assert h.chi == l.chi and abs(h.chi - SPIN_CHI) <= 0.15, h.chi
    assert chirp_mass(h.m1, h.m2) == pytest.approx(chirp_mass(*SPIN_M), rel=0.03)
    dt = h.t_peak - l.t_peak
    assert dt > 0 and abs(dt - 0.0011) < 0.0005, dt


def test_spin_search_beats_non_spinning(spinning):
    # the spinning fit takes more of the injected power than the best non-spinning template (the GW151226 case)
    comp, states, ev = spinning
    flat = SignalComponent({"spin_grid": None}).fit_event(ev)
    rho2 = lambda st: sum(abs(s.snr) ** 2 for s in st.values())
    assert flat["H1"].chi == 0.0
    assert rho2(states) > rho2(flat) + 5, (rho2(states), rho2(flat))


def test_chi_fixed_with_previous(spinning):
    comp, states, ev = spinning
    from dataclasses import replace
    previous = {ifo: replace(st, chi=-0.1) for ifo, st in states.items()}
    again = comp.fit_event(ev, previous)
    assert all(st.chi == -0.1 for st in again.values())


def test_spin_grid_values():
    assert SignalComponent()._spins() == [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert SignalComponent({"spin_grid": None})._spins() == [0.0]


def test_psd_falls_back_when_the_span_starts_inside_the_psd_gap():
    """v1.3.1: a cropped span whose start lies after (protected start - PSD_GAP) uses the unprotected stretches
    after the window instead of failing on an empty series."""
    fs, t0 = 1024, 1000.0
    rng = np.random.default_rng(0)
    seg = Segment(rng.standard_normal(200 * fs) * 1e-21, fs, t0, "H1", "x",
                  masks=(Interval(t0 + 10, t0 + 15, "protected"),))
    comp = SignalComponent()
    psd = comp._psd(seg, t0 + 14, 1 / 8, 8 * fs // 2 + 1)
    assert np.all(np.isfinite(np.asarray(psd))) and np.asarray(psd)[200] > 0


def test_template_longer_than_the_data_is_truncated_at_its_start():
    """v1.3.1: a light binary's template from f_lower outlasting the data window keeps its merger end."""
    comp = SignalComponent()
    s = TimeSeries(np.zeros(8 * 1024), delta_t=1 / 1024)
    h = comp._template(5.0, 4.0, s)
    assert len(h) == len(s) and np.all(np.isfinite(h.numpy()))
    a = np.abs(h.numpy())
    assert a.argmax() < 0.05 * len(a) or a.argmax() > 0.95 * len(a)    # merger at t = 0 (wrapped)
