"""The hard gate for the generic configuration: gates and the census exclusions built from other components'
states must never let a protected sample influence a noise fit. A hard-edged x1000 burst inside the protected
window, the gated components in a backfitting run: every noise template bit-identical."""
import numpy as np
import pytest

from overtone.core import Event, Interval, Segment, refine
from overtone.models.calibration.model import CalibrationComponent
from overtone.models.mains.model import MainsComponent
from overtone.models.resonance.model import ResonanceComponent

FS, T, T0 = 512.0, 512.0, 1e9
GPS = T0 + 300.0


def _event(burst, seed, mains):
    rng = np.random.default_rng(seed)
    t = np.arange(int(FS * T)) / FS
    segs = {}
    for i, ifo in enumerate(("H1", "L1")):
        x = rng.standard_normal(len(t)) * np.sqrt(FS / 2)
        x += 40.0 * np.cos(2 * np.pi * 36.7 * t + 0.3)                       # calibration line (present)
        x += 30.0 * np.cos(2 * np.pi * 100.3 * t + 0.7) * (1 + 0.01 * np.sin(2 * np.pi * t / 200))   # violin-like
        if mains and ifo == "L1":                                            # mains only in L1
            x += 60.0 * np.cos(2 * np.pi * 60.002 * t + 0.2 * np.sin(2 * np.pi * t / 50))
        if burst:
            w = (t >= 299) & (t < 300.5)
            x[w] += 1000.0 * np.sqrt(FS / 2) * np.cos(2 * np.pi * 36.7 * t[w])
        segs[ifo] = Segment(x, FS, T0, ifo, "synthetic", masks=(Interval(GPS - 4, GPS + 1, "protected"),))
    return Event("synthetic", GPS, segs)


def _components():
    return [MainsComponent(),
            CalibrationComponent({"gain_aware": False, "frequencies": {"H1": (36.7, 331.9), "L1": (36.7, 34.7)}}),
            ResonanceComponent({"bands": {}, "census": True, "census_regions": ((20.0, 200.0),),
                                "exclude_from": ("mains", "calibration"), "sweeps": 2})]


@pytest.mark.parametrize("seed", [0])
def test_gated_run_protected_burst_bit_identical(seed):
    a = refine(_event(False, seed, True), _components(), max_passes=2)
    b = refine(_event(True, seed, True), _components(), max_passes=2)
    assert a.states["mains"]["H1"].harmonics == () and a.states["mains"]["L1"].harmonics == (1, 2, 3)
    assert [ln.present for ln in a.states["calibration"]["H1"].lines] == [True, False]
    for name in ("mains", "calibration", "resonance"):
        for ifo in ("H1", "L1"):
            assert np.array_equal(a.templates[name][ifo], b.templates[name][ifo]), (name, ifo)
    # the census left the calibration line and the L1 mains band to their components
    for ifo in ("H1", "L1"):
        bands = a.states["resonance"][ifo].bands
        assert not any(bb.lo <= 36.7 <= bb.hi for bb in bands)
        assert any(bb.lo <= 100.3 <= bb.hi for bb in bands)
    assert not any(bb.lo <= 60.0 <= bb.hi for bb in a.states["resonance"]["L1"].bands)
