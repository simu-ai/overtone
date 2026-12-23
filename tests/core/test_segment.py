import numpy as np
import pytest
from gwpy.timeseries import TimeSeries

import overtone.data
from overtone.core import Event, Interval, Segment

T0 = 1000.0


def seg(masks=(), ifo="H1", data=None):
    data = np.zeros(160) if data is None else data
    return Segment(data, 16.0, T0, ifo, "EV", tuple(masks))


def test_fit_mask_excludes_protected():
    s = seg([Interval(T0 + 2, T0 + 3)])
    assert s.fit_mask().sum() == 160 - 16


def test_interval_clipped_at_edge():
    s = seg([Interval(T0 - 5, T0 + 1)])
    m = s.fit_mask()
    assert not m[:16].any() and m[16:].all()
    assert s.masks[0].start == T0


def test_interval_outside_dropped():
    assert len(seg([Interval(T0 - 9, T0 - 1), Interval(T0 + 50, T0 + 60)]).masks) == 0


def test_full_cover_raises():
    with pytest.raises(ValueError):
        seg([Interval(T0 - 1, T0 + 100)])


def test_nan_rejected():
    d = np.zeros(160)
    d[3] = np.nan
    with pytest.raises(ValueError, match="H1"):
        seg(data=d)


def test_times_and_properties():
    s = seg()
    assert s.n == 160 and s.duration == 10.0
    assert s.times[0] == 0 and s.times[16] == 1.0 and s.times.dtype == np.float64


def test_with_data_keeps_metadata():
    s = seg([Interval(T0 + 2, T0 + 3)], ifo="L1")
    new = s.with_data(np.ones(160))
    assert (new.fs, new.t0, new.ifo, new.event, new.masks) == (s.fs, s.t0, s.ifo, s.event, s.masks)
    assert new.data.sum() == 160 and s.data.sum() == 0
    ev = Event("EV", T0 + 5, {"H1": seg(), "L1": s}).with_data({"L1": np.ones(160)})
    assert ev.segments["L1"].data.sum() == 160 and ev.segments["H1"].data.sum() == 0


def _fake_strain(nan_ifos):
    def fake(event, ifo, start, end):
        n = int((end - start) * 16)
        v = np.ones(n)
        if ifo in nan_ifos:
            v[:16] = np.nan
        return TimeSeries(v, sample_rate=16, t0=start)
    return fake


def test_load_event_nan_gap_raises(monkeypatch):
    monkeypatch.setattr(overtone.data, "load_strain", _fake_strain({"L1"}))
    with pytest.raises(ValueError, match="L1"):
        overtone.data.load_event(t0=1126259000, duration=100)


def test_load_event_builds_segments(monkeypatch):
    monkeypatch.setattr(overtone.data, "load_strain", _fake_strain(set()))
    ev = overtone.data.load_event(t0=1126259000, duration=1000)
    assert set(ev.segments) == {"H1", "L1"} and ev.gps == 1126259462.4
    s = ev.segments["H1"]
    assert s.fs == 16 and s.n == 16000
    assert (s.masks[0].start, s.masks[0].end) == (1126259458.4, 1126259463.4)
    assert s.fit_mask().sum() == 16000 - 80
