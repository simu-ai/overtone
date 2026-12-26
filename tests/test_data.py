"""Event registry: the default analysis span."""
from overtone import data


def test_default_span_keeps_min_pre_seconds_before_an_early_merger():
    url = "https://example.org/H-H1_GWOSC_O4a_4KHZ_R1-1000000000-4096.hdf5"
    data.register_event("GWTEST_EARLY", 1000000000 + 210.4, url)
    data.register_event("GWTEST_MID", 1000000000 + 2048.0, url)
    assert data.default_t0("GWTEST_MID") == 1000000000 + data.SPAN_OFFSET
    t0 = data.default_t0("GWTEST_EARLY")
    assert t0 == 1000000000 + 210.4 - data.MIN_PRE
    assert data.default_t0("GW150914") == 1126256896.0
