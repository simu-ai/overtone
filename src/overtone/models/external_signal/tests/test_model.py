import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import numpy as np
import pytest

from overtone.core import Event, Interval, Segment
from overtone.models.external_signal import pe
from overtone.models.external_signal.model import COMPONENT, ExternalSignalComponent

pytestmark = pytest.mark.slow

FS, T, NOISE = 2048, 128, 1e-23
GPS = 1126259462.4
T0 = GPS - 96
NAMES = ("mass_1", "mass_2", "theta_jn", "phi_jl", "tilt_1", "tilt_2", "phi_12", "a_1", "a_2", "phase",
         "luminosity_distance", "geocent_time", "ra", "dec", "psi", "chi_eff", "log_likelihood")


def _samples():
    rows = []
    for k, ll in enumerate((1.0, 5.0, 2.0)):
        rows.append((36.0 + k, 30.0, 2.7, 1.0, 0.5, 0.7, 1.0, 0.3, 0.2, 1.1, 450.0, GPS + 0.002 * k, 1.95, -1.27,
                     0.8, 0.0, ll))
    return np.array(rows, dtype=[(n, "f8") for n in NAMES]), {"f_ref": 20.0, "f_low": 20.0}


def _event(comp, scale=1.0, sample=1):
    s, meta = comp.settings["samples"]
    rng = np.random.default_rng(3)
    segs, inj = {}, {}
    for ifo in ("H1", "L1"):
        seg = Segment(np.zeros(T * FS), FS, T0, ifo, "synthetic", masks=(Interval(GPS - 4, GPS + 1),))
        h, _ = comp.strain(s[sample], {**meta, "release": "injected"}, seg)
        inj[ifo] = h
        segs[ifo] = Segment(NOISE * rng.standard_normal(T * FS) + scale * h, FS, T0, ifo, "synthetic",
                            masks=seg.masks)
    return Event("synthetic", GPS, segs), inj


@pytest.fixture(scope="module")
def fitted():
    comp = ExternalSignalComponent({"samples": _samples()})
    event, inj = _event(comp, scale=1.2)
    return comp, event, inj, comp.fit_event(event)


def test_component_contract():
    assert COMPONENT is ExternalSignalComponent
    assert COMPONENT.kind == "signal" and COMPONENT.name == "external_signal"


def test_pick_maxl_and_index():
    s, _ = _samples()
    assert pe.pick(s)[0] == 1
    assert pe.pick(s, 2)[0] == 2


def test_strain_lives_in_protected_window(fitted):
    comp, event, inj, st = fitted
    for ifo, seg in event.segments.items():
        t = seg.t0 + np.arange(seg.n) / seg.fs
        outside = (t < GPS - 4) | (t > GPS + 1)
        assert np.all(inj[ifo][outside] == 0) and np.any(inj[ifo] != 0)
        tpl = comp.template(st[ifo], seg)
        assert np.all(tpl[outside] == 0)
        assert st[ifo].lost < 1e-3


def test_common_amplitude_recovered(fitted):
    comp, event, inj, st = fitted
    assert st["H1"].amplitude == st["L1"].amplitude
    assert st["H1"].amplitude == pytest.approx(1.2, abs=0.05)
    for ifo, seg in event.segments.items():
        np.testing.assert_allclose(comp.template(st[ifo], seg), 1.2 * inj[ifo], atol=0.05 * np.abs(inj[ifo]).max())
        # matched-filter SNR at the sample's own time and phase: |h| x 1.2 up to noise, phase ~ 0
        assert abs(st[ifo].snr) == pytest.approx(1.2 * st[ifo].sigma, abs=2.0)
        assert abs(np.angle(st[ifo].snr)) < 0.15


def test_state_and_peak_time(fitted):
    comp, event, inj, st = fitted
    s = st["H1"]
    assert s.sample == 1 and s.provenance["sample_choice"] == "maxL"
    assert (s.m1, s.m2) == (37.0, 30.0)
    for ifo, seg in event.segments.items():   # merger within a few ms of the sample's geocent time
        assert abs(seg.t0 + st[ifo].t_peak - (GPS + 0.002)) < 0.015
    from pycbc.detector import Detector       # H1 - L1 is exactly the sample's sky delay
    tg = GPS + 0.002
    sky = (Detector("H1").time_delay_from_earth_center(1.95, -1.27, tg)
           - Detector("L1").time_delay_from_earth_center(1.95, -1.27, tg))
    seg = event.segments
    assert (seg["H1"].t0 + st["H1"].t_peak) - (seg["L1"].t0 + st["L1"].t_peak) == pytest.approx(sky, abs=1e-6)
    assert comp.footprint("H1").bands == ((20.0, FS / 2),)


def test_amplitude_none_and_previous(fitted):
    comp, event, inj, st = fitted
    c2 = ExternalSignalComponent({"samples": _samples(), "amplitude": None, "sample": 2})
    st2 = c2.fit_event(event)
    assert st2["H1"].amplitude == 1.0 and st2["H1"].sample == 2
    st3 = comp.fit_event(event, previous=st)
    assert st3["H1"].psd is st["H1"].psd and st3["H1"].t_peak == st["H1"].t_peak
