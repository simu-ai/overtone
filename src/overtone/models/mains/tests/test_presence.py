"""Presence gate (v1.4): track only where the 60 Hz line is strong enough; protected samples never enter."""
from dataclasses import replace

import numpy as np

from overtone.core import Interval, Segment
from overtone.models.mains.model import MainsComponent

FS, T = 512, 256


def _segment(amp, burst=False, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(FS * T) / FS
    x = rng.standard_normal(len(t))
    x += amp * np.cos(2 * np.pi * 60.003 * t + 0.4)
    if burst:
        w = (t >= 101) & (t < 104)
        x[w] += 1000.0 * np.sqrt(FS / 2) * np.cos(2 * np.pi * 60.0 * t[w])     # hard-edged x1000 burst on the line
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=(Interval(1e9 + 100, 1e9 + 105),))


def test_absent_line_gives_empty_state():
    comp = MainsComponent()
    seg = _segment(0.0)
    st = comp.fit(seg)
    assert st.harmonics == () and not st.params["presence"]["present"]
    assert np.all(comp.template(st, seg) == 0)
    assert comp.occupied(st, "H1") == ()


def test_present_line_is_tracked():
    comp = MainsComponent()
    st = comp.fit(_segment(1.0))
    gate = st.params["presence"]
    assert gate["present"] and gate["snr2"] > gate["min_snr2"]
    assert st.harmonics == (1, 2, 3)
    assert (59.0, 61.0) in comp.occupied(st, "H1")


def test_gate_off_always_tracks():
    st = MainsComponent({"presence": None}).fit(_segment(0.0))
    assert st.harmonics == (1, 2, 3)


def test_gate_ignores_protected_burst():
    """A x1000 burst on the line inside the protected window leaves the gate statistic (and decision) bit-identical,
    for an absent and a present line."""
    comp = MainsComponent()
    for amp in (0.0, 1.0):
        a, b = comp.presence(_segment(amp)), comp.presence(_segment(amp, burst=True))
        assert a == b
    st0, st1 = comp.fit(_segment(0.0)), comp.fit(_segment(0.0, burst=True))
    assert st0.harmonics == st1.harmonics == ()
