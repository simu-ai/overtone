"""Presence gate and per-run catalogue (v1.2): absent lines are not fitted; protected samples never enter."""
import numpy as np

from overtone.core import Interval, Segment
from overtone.models.calibration.model import CATALOGUE, CalibrationComponent, catalogue, run_of

FS, T = 4096, 256
WINDOW = Interval(1e9 + 100, 1e9 + 105)


def _segment(lines, burst=False, seed=0, t0=1e9):
    rng = np.random.default_rng(seed)
    t = np.arange(FS * T) / FS
    x = rng.standard_normal(t.size)
    for f, a in lines:
        x += a * np.cos(2 * np.pi * f * t + 0.3)
    if burst:
        w = (t >= 101) & (t < 104)
        x[w] += 1000.0 * np.sqrt(FS / 2) * np.cos(2 * np.pi * 36.7 * t[w])     # hard-edged x1000 burst on a line
    return Segment(x, FS, t0, "H1", "synthetic", masks=(Interval(t0 + 100, t0 + 105),))


def _comp(**kw):
    return CalibrationComponent({"gain_aware": False, "frequencies": {"H1": (35.9, 36.7, 331.9)}, **kw})


def test_absent_lines_not_fitted():
    comp = _comp()
    seg = _segment([(36.7, 0.05)])
    st = comp.fit(seg)
    got = {round(ln.frequency, 1): ln.present for ln in st.lines}
    assert got == {35.9: False, 36.7: True, 331.9: False}
    assert all(ln.amplitude == 0 for ln in st.lines if not ln.present)
    assert comp.occupied(st, "H1") == ((st.lines[1].frequency - 0.1, st.lines[1].frequency + 0.1),)
    # the template is the present line only
    ref = _comp(frequencies={"H1": (36.7,)}).fit(seg)
    assert np.allclose(comp.template(st, seg), _comp().template(ref, seg))


def test_gate_off_fits_every_line():
    st = _comp(presence_alpha=None).fit(_segment([(36.7, 0.05)]))
    assert all(ln.present for ln in st.lines)


def test_gate_ignores_protected_burst():
    comp = _comp()
    a, b = comp.fit(_segment([(36.7, 0.05)])), comp.fit(_segment([(36.7, 0.05)], burst=True))
    assert [ln.presence_z for ln in a.lines] == [ln.presence_z for ln in b.lines]
    assert [ln.present for ln in a.lines] == [ln.present for ln in b.lines]
    assert np.array_equal(comp.template(a, _segment([])), comp.template(b, _segment([])))


def test_run_catalogue():
    assert run_of(1126259462.4) == "O1" and run_of(1186741861.5) == "O2" and run_of(1242442967.4) == "O3"
    assert catalogue("H1", 1126259462.4) == CATALOGUE["O1"]["H1"]
    assert catalogue("L1", 1242442967.4) == CATALOGUE["O3"]["L1"]
    assert set(catalogue("H1", 1e9)) >= set(CATALOGUE["O1"]["H1"]) | set(CATALOGUE["O3"]["H1"])   # unknown run
    st = CalibrationComponent({"gain_aware": False, "frequencies": "auto"}).fit(
        _segment([(331.9, 0.05)], t0=1126259000.0))
    assert [round(ln.frequency, 1) for ln in st.lines if ln.present] == [331.9]
