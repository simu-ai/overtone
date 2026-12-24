"""Per-run comb search (v0.4): finds a comb that is not in any list, precisely enough to fold; protected samples
never enter."""
import numpy as np
import pytest

from overtone.core import Interval, Segment
from overtone.models.comb.model import CombComponent
from overtone.models.comb.search import search

FS, T = 4096, 512
SP, OFF = 1.2345671, 0.3127
MASK = (Interval(1e9 + 200, 1e9 + 205),)


def _segment(seed=0, burst=False, comb=True):
    rng = np.random.default_rng(seed)
    t = np.arange(FS * T) / FS
    x = rng.standard_normal(t.size)
    if comb:
        for k in range(15, 60):                       # 18.8 ... 73.1 Hz, mains band 59.5-60.5 has none here
            x += 0.02 * np.cos(2 * np.pi * (k * SP + OFF) * t + 0.3 * k)
    x += 0.03 * np.cos(2 * np.pi * 41.777 * t)          # an unrelated line
    if burst:
        w = (t >= 201) & (t < 204)
        x[w] += 1000.0 * rng.standard_normal(w.sum())
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=MASK)


def _comp():
    return CombComponent({"combs": {"H1": ()}, "exclude": {"H1": ()}, "search": {}, "fmax": 200.0})


def test_search_on_frequencies():
    F = np.sort(np.r_[np.arange(10, 40) * SP + OFF, [21.1, 33.33, 47.9]])
    c = search(F)
    assert len(c) == 1 and abs(c[0].spacing - SP) < 1e-9 and abs(c[0].offset - OFF) < 1e-6 and c[0].teeth == 30


def test_finds_unlisted_comb_and_fits_it():
    comp = _comp()
    seg = _segment()
    st = comp.fit(seg)
    present = [c for c in st.combs if c.present]
    assert len(present) == 1
    c = present[0]
    assert abs(c.spacing - SP) * 60 * T < 0.1          # the fold's precision rule: k_max * error << 1 / (2 T)
    assert abs(c.offset - OFF) < 0.1 / T * 60
    assert len(c.k) >= 40
    assert comp.occupied(st, "H1")


def test_no_comb_no_candidate():
    st = _comp().fit(_segment(comb=False))
    assert not any(c.present for c in st.combs)


def test_search_protected_burst_bit_identical():
    comp = _comp()
    a, b = comp.fit(_segment()), comp.fit(_segment(burst=True))
    assert [(c.name, c.spacing, c.offset) for c in a.combs] == [(c.name, c.spacing, c.offset) for c in b.combs]
    for x, y in zip(a.combs, b.combs):
        assert np.array_equal(x.k, y.k) and np.array_equal(x.amp, y.amp)
    seg = _segment()
    assert np.array_equal(comp.template(a, seg), comp.template(b, seg))


def test_later_passes_reuse_the_search():
    comp = _comp()
    first = comp.fit(_segment())
    assert first.searched
    later = comp.fit(_segment(comb=False), previous=first)     # the same candidates are folded (and fail)
    assert later.searched == first.searched
    assert [c.name for c in later.combs] == [c.name for c in first.combs] and not any(c.present for c in later.combs)
    # occupied: every tooth of the present comb in its fold range, kept or not
    occ = comp.occupied(first, "H1")
    c = next(c for c in first.combs if c.present)
    assert len(occ) >= int((c.fmax - c.fmin) / c.spacing)
