import numpy as np

from overtone.core import Interval, Segment
from overtone.models.comb.model import COMPONENT, CombComponent, tooth_amplitudes, _Decimator

FS, T = 4096, 256


def _settings(fmax=400.0, **kw):
    comb = dict(name="c", spacing=1.7, offset=0.3, sideband_spacing=0.2, sideband_orders=(1,), fmax=fmax)
    absent = dict(name="absent", spacing=2.3, offset=0.0, fmax=fmax)
    return {"combs": {"H1": (comb, absent)}, "exclude": {"H1": ()}, "fmin": 15.0, **kw}


def _synthetic(burst=False, seed=0, masks=(), scale=1.0):
    rng = np.random.default_rng(seed)
    t = np.arange(FS * T) / FS
    x = rng.standard_normal(t.size)
    truth = np.zeros_like(t)
    for k, amp in ((12, 0.08), (40, 0.05), (101, 0.03), (200, 0.004)):       # last tooth sub-threshold
        truth += scale * amp * np.cos(2 * np.pi * (k * 1.7 + 0.3) * t + 0.1 * k)
    truth += scale * 0.04 * np.cos(2 * np.pi * (40 * 1.7 + 0.3 + 0.2) * t)   # a +1 sideband tooth
    truth += scale * 0.03 * np.cos(2 * np.pi * (60 * 1.7 + 0.3 + 0.2) * t)   # and a second one
    x += truth
    if burst:
        w = (t >= 100) & (t < 104)
        x[w] += 1e3 * rng.standard_normal(w.sum())                            # hard-edged, inside the window
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=masks), truth


def test_recovers_teeth_and_sideband():
    seg, truth = _synthetic()
    comp = COMPONENT(_settings())
    state = comp.fit(seg)
    main, sb, absent = state.combs
    assert main.present and sb.present and not absent.present
    assert len(absent.k) == 0
    amps = dict(zip(main.k, main.amp))
    for k, amp in ((12, 0.08), (40, 0.05), (101, 0.03)):
        assert abs(abs(amps[k]) - amp) < 4 * np.sqrt(2 / seg.n) + 0.05 * amp
    assert 40 in sb.k and 60 in sb.k
    tpl = comp.template(state, seg)
    assert tpl.shape == (seg.n,) and tpl.dtype == np.float64
    assert np.mean((tpl - truth) ** 2) < 0.1 * np.mean(truth ** 2)


def test_absent_comb_contributes_nothing():
    seg, _ = _synthetic(scale=0.0)
    state = COMPONENT(_settings()).fit(seg)
    assert all(not c.present and len(c.k) == 0 for c in state.combs)
    assert not np.any(COMPONENT(_settings()).template(state, seg))


def test_sideband_needs_its_parent():
    s = _settings()
    s["min_sig_teeth"], s["stack_z"] = 10 ** 6, 1e9    # the main comb cannot pass: its sideband must follow
    state = COMPONENT(s).fit(_synthetic()[0])
    assert not any(c.present for c in state.combs)


def test_many_weak_teeth_pass_on_the_stack():
    rng = np.random.default_rng(3)
    t = np.arange(FS * T) / FS
    x = rng.standard_normal(t.size)
    for k in range(9, 230):                              # 221 teeth at snr2 ~ 2 each: none passes alone
        x += np.sqrt(2 * 2 / t.size) * np.cos(2 * np.pi * (k * 1.7 + 0.3) * t + k)
    s = _settings()
    state = COMPONENT(s).fit(Segment(x, FS, 1e9, "H1", "synthetic"))
    main = state.combs[0]
    assert main.n_sig < 2 and main.present and main.stack_z > s.get("stack_z", 6.0)
    assert not state.combs[2].present


def test_decimated_amplitudes_match_exact():
    seg, _ = _synthetic()
    comp = COMPONENT(_settings(fmax=100.0))
    z, use = comp._prepare(seg)
    K = int(100 / 1.7)
    exact = tooth_amplitudes(z, use.sum(), FS, 1.7, 0.3, K)
    zz, fz, q = _Decimator(z, FS).get(100.0)
    assert q >= 8
    dec = tooth_amplitudes(zz, use.sum(), fz, 1.7, 0.3, K, q)
    noise = np.sqrt(2 / use.sum())
    assert np.max(np.abs(dec - exact)[9:]) < 0.05 * noise        # teeth >= 15 Hz: well below the noise


def test_protected_window_does_not_change_the_fit():
    mask = (Interval(1e9 + 100, 1e9 + 104),)
    comp = COMPONENT(_settings())
    s0 = comp.fit(_synthetic(masks=mask)[0])
    s1 = comp.fit(_synthetic(burst=True, masks=mask)[0])
    for a, b in zip(s0.combs, s1.combs):
        assert np.array_equal(a.k, b.k) and np.array_equal(a.amp, b.amp)


def test_registry_shape():
    assert COMPONENT is CombComponent
    assert CombComponent.kind == "noise"
    fp = CombComponent().footprint("L1")
    assert (15.0, 60.0) in fp.bands


def test_lattice_and_significant_selection():
    from overtone.models.comb.model import lattice_mask
    f = np.arange(0, 20000) * 0.1
    m = lattice_mask(f, (22.7, 25.6), 1e-4)
    on = {round(x, 1) for x in f[m]}
    assert {0.0, 22.7, 25.6, 48.3, 73.9, 196.1, 1665.4} <= on        # a, b >= 0
    assert 2.9 not in on and 34.3 not in on                          # 25.6 - 22.7, 2*25.6 - 22.7 (difference lines)
    rng = np.random.default_rng(4)
    t = np.arange(FS * T) / FS
    x = rng.standard_normal(t.size) + 0.05 * np.cos(2 * np.pi * 73.9 * t) + 0.05 * np.cos(2 * np.pi * 34.3 * t)
    s = {"combs": {"H1": (dict(name="g", spacing=0.1, fmax=200.0, lattice=(22.7, 25.6), select="significant"),)},
         "exclude": {"H1": ()}}
    c = COMPONENT(s).fit(Segment(x, FS, 1e9, "H1", "synthetic")).combs[0]
    assert c.present and list(np.round(c.k * 0.1, 1)) == [73.9]      # only the significant lattice tooth
