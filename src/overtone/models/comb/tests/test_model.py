"""Comb model tests on simulated white noise (sigma = 1 per sample).

Notation for the derived thresholds: N = number of samples the fit uses (``_prepare``'s ``use``). A tooth's
amplitude is a = (2/N) sum x exp(-2 pi i f t), so for noise each of Re a, Im a has variance 2/N and E|a|^2 = 4/N
(the "noise" a tooth's snr2 is measured against).
"""
import dataclasses

import numpy as np
import pytest

from overtone.core import Decomposition, Event, Interval, Segment, refine
from overtone.core.registry import get
from overtone.models.comb.model import (COMPONENT, CombComponent, CombState, _Transform, lattice_mask,
                                        tooth_amplitudes)

FS, T = 4096, 256
TEETH = ((12, 0.08), (40, 0.05), (101, 0.03), (200, 0.004))          # last tooth: snr2 ~ 4, sub-threshold
SIDEBAND = ((40, 0.04), (60, 0.03))                                   # +1 sideband teeth


def _settings(fmax=400.0, **kw):
    comb = dict(name="c", spacing=1.7, offset=0.3, sideband_spacing=0.2, sideband_orders=(1,), fmax=fmax)
    absent = dict(name="absent", spacing=2.3, offset=0.0, fmax=fmax)
    return {"combs": {"H1": (comb, absent)}, "exclude": {"H1": ()}, "fmin": 15.0, **kw}


def _synthetic(burst=False, seed=0, masks=(), scale=1.0):
    rng = np.random.default_rng(seed)
    t = np.arange(FS * T) / FS
    x = rng.standard_normal(t.size)
    truth = np.zeros_like(t)
    for k, amp in TEETH:
        truth += scale * amp * np.cos(2 * np.pi * (k * 1.7 + 0.3) * t + 0.1 * k)
    for k, amp in SIDEBAND:
        truth += scale * amp * np.cos(2 * np.pi * (k * 1.7 + 0.3 + 0.2) * t)
    x += truth
    if burst:
        w = (t >= 100) & (t < 104)                                           # exactly the protected window
        x[w] += 1e3 * rng.standard_normal(w.sum())                            # hard edges
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=masks), truth


def _n_used(comp, seg):
    return int(comp._prepare(seg)[1].sum())


def test_recovers_teeth_and_sideband():
    seg, truth = _synthetic()
    comp = COMPONENT(_settings())
    state = comp.fit(seg)
    main, sb, absent = state.combs
    assert main.present and sb.present and not absent.present
    assert len(absent.k) == 0
    N = _n_used(comp, seg)
    amps = dict(zip(main.k, main.amp))
    for k, amp in TEETH[:3]:
        # |a| scatters radially with sd sqrt(2/N): 4 sd is a two-sided 6e-5 tail per tooth. The James-Stein weight
        # 1 - 1/snr2 biases |a| low by amp/snr2 = amp * (4/N) / amp^2 (0.1 sd for the weakest tooth): allowed.
        assert abs(abs(amps[k]) - amp) < 4 * np.sqrt(2 / N) + 4 / (N * amp)
    assert 40 in sb.k and 60 in sb.k
    tpl = comp.template(state, seg)
    assert tpl.shape == (seg.n,) and tpl.dtype == np.float64
    # Template error = the noise teeth that survive (snr2 = s > 1) plus the error on the true teeth. A noise tooth
    # with s ~ Exp(1) contributes power (4/N) (s - 1)^2 / s / 2 after shrinkage: mean 0.2194 * 2/N, sd 0.5714 * 2/N
    # (integrals over s > 1 of exp(-s)). Over the n_allowed teeth of the present combs, allow the mean + 5 sd,
    # plus 2/N per true tooth for their estimation error (checked: 4 seeds give 1.02-1.29 x the mean).
    n = sum(c.n_allowed for c in state.combs if c.present)
    bound = 2 / N * (0.2194 * n + 5 * 0.5714 * np.sqrt(n) + len(TEETH) + len(SIDEBAND))
    assert np.mean((tpl - truth) ** 2) < bound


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
    # 221 teeth of |a|^2 = 2 * (4/N): each has E[snr2] = 3 but only P ~ 1e-3 of passing the ~F(2,22) Bonferroni
    # threshold (~ 13 at 226 teeth, p = 0.01), so the loud test fails. The stack sum(snr2 - 1) ~ 221 * 2 = 442
    # against shifted copies with mean 0 and sd ~ sqrt(226) ~ 15: z ~ 29, far above the 6 needed.
    for k in range(9, 230):
        x += np.sqrt(2 * 2 / t.size) * np.cos(2 * np.pi * (k * 1.7 + 0.3) * t + k)
    s = _settings()
    state = COMPONENT(s).fit(Segment(x, FS, 1e9, "H1", "synthetic"))
    main = state.combs[0]
    assert main.n_sig < 2 and main.present and main.stack_z > CombComponent.default_settings()["stack_z"]
    assert not state.combs[2].present


def test_decimated_amplitudes_match_exact():
    seg, _ = _synthetic()
    comp = COMPONENT(_settings(fmax=100.0))
    z, use = comp._prepare(seg)
    K = int(100 / 1.7)
    exact = tooth_amplitudes(z, use.sum(), FS, 1.7, 0.3, K)
    zz, fz, q = _Transform(z, use.sum(), FS)._decimated(100.0)
    assert q >= 8
    dec = tooth_amplitudes(zz, use.sum(), fz, 1.7, 0.3, K, q)
    noise = np.sqrt(2 / use.sum())
    # The decimated copy drops only content >= 10 Hz above the highest tooth. z has hard edges (the end tapers'
    # cut), so that content leaks into a tooth with a ~1/(pi T df) kernel: rms ~ noise / (pi sqrt(10 Hz * T)) =
    # 0.006 noise, max over ~50 teeth (Rayleigh) ~ 0.02 noise. 0.05 noise leaves a factor 2.5.
    assert np.max(np.abs(dec - exact)[9:]) < 0.05 * noise        # teeth >= 15 Hz


def test_fft_fold_matches_direct_dft():
    # On the 1/T grid the teeth are read off one FFT. Compare with a direct DFT whose phase is computed exactly
    # (integer j*n mod N). Both differ from the exact value only by float64 rounding: the FFT by ~eps log2(N)
    # ||z||, the direct sum by ~eps sqrt(N) ||z|| (pairwise summation, per-sample rounding of the exponential),
    # times 2/n_used; allow 10x that.
    seg, _ = _synthetic()
    comp = COMPONENT(_settings())
    z, use = comp._prepare(seg)
    n, N = int(use.sum()), len(z)
    spacing, offset, K = 2.0, 0.25, 1000                      # spacing*T = 512, offset*T = 64 bins
    a = _Transform(z, n, FS).teeth(spacing, offset, K, (0.0, -0.5, 7.0))
    idx = np.arange(N, dtype=np.int64)
    eps = np.finfo(float).eps
    tol = 10 * eps * (np.log2(N) + np.sqrt(N)) * np.linalg.norm(z) * 2 / n
    for k in (8, 60, 400, 990):
        j = 512 * k + 64
        for row, shift in ((0, 0.0), (1, -0.5), (2, 7.0)):
            ph = 2 * np.pi * ((2 * j + int(2 * shift)) * idx % (2 * N)) / (2 * N)   # exact phase, half bins too
            direct = 2 * np.sum(z * np.exp(-1j * ph)) / n
            assert abs(a[row, k - 0] - direct) < tol, (k, shift, abs(a[row, k] - direct), tol)


@pytest.mark.parametrize("seed", range(5))
def test_lone_line_does_not_make_a_comb_present(seed):
    # One unrelated line (SNR^2 50) on one tooth of a 6-tooth comb: the loud test needs 2 teeth, and the stack
    # leaves out the loudest min_sig_teeth teeth and clips the rest, so neither test may pass. (Before the stack
    # was made robust, this case was declared present in 39 of 40 seeds.) The remaining teeth are noise: their
    # clipped stack has sd >= sqrt(n) and must stay below z = 6 (a > 6 sd event).
    fs, T = 1024, 512
    rng = np.random.default_rng(seed)
    t = np.arange(fs * T) / fs
    comp = COMPONENT({"combs": {"L1": (dict(name="c", spacing=11.98486, fmax=100.0),)}, "exclude": {"L1": ()}})
    x = rng.standard_normal(t.size)
    n_used = _n_used(comp, Segment(x, fs, 1e9, "L1", "synthetic"))
    x += np.sqrt(50 * 4 / n_used) * np.cos(2 * np.pi * 2 * 11.98486 * t + rng.uniform(0, 2 * np.pi))
    c = comp.fit(Segment(x, fs, 1e9, "L1", "synthetic")).combs[0]
    assert not c.present and len(c.k) == 0


def test_tooth_next_to_an_off_tooth_line_is_dropped():
    # On-grid comb (spacing 2 Hz = 512 bins at T = 256 s) with real teeth at 20, 60, 100 Hz, and a loud unrelated
    # line 9.3 bins above the 40 Hz tooth. Its sidelobe leaks into that tooth (|a|^2 >> noise), but the hour's
    # spectrum there peaks half a bin away, not on the tooth: the tooth must not be kept.
    rng = np.random.default_rng(5)
    t = np.arange(FS * T) / FS
    x = rng.standard_normal(t.size)
    for f, amp in ((20.0, 0.05), (60.0, 0.05), (100.0, 0.05), (40.0 + 9.3 / T, 3.0)):
        x += amp * np.cos(2 * np.pi * f * t)
    comp = COMPONENT({"combs": {"H1": (dict(name="c", spacing=2.0, fmax=120.0),)}, "exclude": {"H1": ()}})
    seg = Segment(x, FS, 1e9, "H1", "synthetic")
    c = comp.fit(seg).combs[0]
    assert c.present and {10, 30, 50} <= set(c.k)
    tr = _Transform(*(lambda z, u: (z, int(u.sum())))(*comp._prepare(seg)), FS)
    leak = np.abs(tr.teeth(2.0, 0.0, 21)[0, 20]) ** 2 / (4 / _n_used(comp, seg))
    assert leak > 4                        # the leakage alone (|a|^2 / (4/N)) would pass the shrinkage cut
    assert 20 not in c.k


def test_near_coincident_teeth_go_to_the_first_comb():
    # Comb B sits 2 bins (< min_separation = 3) above comb A: B may not use a tooth next to one A kept.
    seg, _ = _synthetic()
    b = dict(name="b", spacing=1.7, offset=0.3 + 2 / T, fmax=400.0)
    s = _settings()
    s["combs"] = {"H1": (s["combs"]["H1"][0], b)}
    a_fit, sb_fit, b_fit = COMPONENT(s).fit(seg).combs
    alone = COMPONENT({**s, "combs": {"H1": (b,)}}).fit(seg).combs[0]
    f_taken = np.r_[a_fit.k * 1.7 + 0.3, sb_fit.k * 1.7 + 0.5]
    fb = np.arange(int((400.0 - b["offset"]) / 1.7) + 1) * 1.7 + b["offset"]
    near = np.array([np.min(np.abs(f_taken - f)) <= 3 / T for f in fb])
    allowed = COMPONENT(s)._allowed(fb, "H1", T, 15.0, 400.0)
    assert np.sum(near & allowed) > 0
    assert b_fit.n_allowed == alone.n_allowed - int(np.sum(near & allowed))


def _assert_states_identical(s0: CombState, s1: CombState):
    assert len(s0.combs) == len(s1.combs)
    for a, b in zip(s0.combs, s1.combs):
        for f in dataclasses.fields(a):
            np.testing.assert_array_equal(getattr(a, f.name), getattr(b, f.name), err_msg=f"{a.name}.{f.name}")


def _on_grid_case(seed, mask, burst):
    # combs on the 1/T grid (2 Hz + 0.25 Hz and 16 Hz + 8 Hz at T = 256 s): the FFT path and the leakage guard
    rng = np.random.default_rng(seed)
    t = np.arange(FS * T) / FS
    x = rng.standard_normal(t.size)
    for k in range(10, 150, 3):
        x += 0.03 * np.cos(2 * np.pi * (2 * k + 0.25) * t + k)
    if burst:
        w = (t >= 100) & (t < 104)                                           # exactly the protected window
        x[w] += 1e3 * rng.standard_normal(w.sum())                            # hard edges
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=mask)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("path", ["off-grid", "on-grid"])
def test_protected_window_does_not_change_the_fit(seed, path):
    # A hard-edged burst filling exactly the protected window (x1000 the noise): every array of the state, and
    # the template, must be identical to the bit. "off-grid": chirp-z path (1.7 Hz spacing); "on-grid": teeth
    # read off the FFT of the hour, with the half-bin leakage guard.
    mask = (Interval(1e9 + 100, 1e9 + 104),)
    if path == "off-grid":
        comp = COMPONENT(_settings())
        clean, dirty = _synthetic(seed=seed, masks=mask)[0], _synthetic(seed=seed, masks=mask, burst=True)[0]
    else:
        comp = COMPONENT({"combs": {"H1": (dict(name="g", spacing=2.0, offset=0.25, fmax=400.0),
                                           dict(name="g8", spacing=16.0, offset=8.0, fmax=2000.0))},
                          "exclude": {"H1": ()}})
        clean, dirty = _on_grid_case(seed, mask, False), _on_grid_case(seed, mask, True)
    s0, s1 = comp.fit(clean), comp.fit(dirty)
    assert s0.combs[0].present                      # the comb path is exercised
    _assert_states_identical(s0, s1)
    np.testing.assert_array_equal(comp.template(s0, clean), comp.template(s1, dirty))


def test_registry_shape():
    assert COMPONENT is CombComponent
    assert get("comb") is CombComponent
    assert CombComponent.kind == "noise" and CombComponent.version == "0.2"
    with pytest.raises(KeyError):
        CombComponent().footprint("V1")


def test_footprint_is_the_possible_teeth():
    comp = COMPONENT(_settings(fmax=100.0, footprint_halfwidth=0.05))
    main = [k * 1.7 + 0.3 for k in range(9, 59)]                 # 15.6 ... 98.9 Hz
    teeth = np.array(main + [f + 0.2 for f in main] + [k * 2.3 for k in range(7, 44)])
    d = np.abs(teeth - 60.0)
    near_mains = (d <= 0.5) & (d > 1e-9)                         # left to the mains model (exactly 60 Hz is kept)
    bands = comp.footprint("H1").bands
    inside = lambda f, bs=bands: any(a <= f <= b for a, b in bs)  # noqa: E731
    assert all(inside(f) for f in teeth[~near_mains])
    assert not any(inside(f) for f in teeth[near_mains])
    assert all(b - a < 0.1 + 0.25 for a, b in bands)              # merged teeth only, no wide bands
    assert min(a for a, _ in bands) >= 15.0 - 0.05
    # with fs, nothing at or above Nyquist (like mains)
    assert max(b for _, b in COMPONENT().footprint("H1", fs=1024).bands) < 512.0
    # the lattice grid: only a*22.7 + b*25.6 teeth
    l1 = COMPONENT().footprint("L1").bands
    assert inside(73.9, l1) and inside(196.1, l1) and not inside(34.3, l1) and not inside(2000.05, l1)
    # a tooth exactly at n*60 Hz is kept (the 8 Hz-odd tooth at 1800 Hz)
    assert inside(1800.0, COMPONENT().footprint("H1").bands)


def test_default_catalogue():
    combs = CombComponent.default_settings()["combs"]
    l1 = {c["name"]: c for c in combs["L1"]}
    h1 = {c["name"]: c for c in combs["H1"]}
    assert tuple(sorted(l1["1.9464Hz"]["sideband_orders"])) == (-1, 1, 2)       # the marginal -2 sideband dropped
    assert {"16Hz", "8Hz-odd", "1Hz+0.5"} <= set(h1)
    assert {"1Hz+0.25", "1.9464Hz", "0.1Hz-grid", "11.985Hz"} <= set(l1)


def test_lattice_and_significant_selection():
    f = np.arange(0, 20000) * 0.1
    m = lattice_mask(f, (22.7, 25.6), 1e-4)
    on = {round(x, 1) for x in f[m]}
    assert {0.0, 22.7, 25.6, 48.3, 73.9, 196.1, 1665.4} <= on        # a, b >= 0
    assert 2.9 not in on and 34.3 not in on                          # 25.6 - 22.7, 2*25.6 - 22.7 (difference lines)
    rng = np.random.default_rng(4)
    t = np.arange(FS * T) / FS
    # 0.05 amplitude: snr2 = 0.05^2 / (4/N) ~ 650, far above the threshold (~ 12 at the 42 lattice teeth); 34.3 Hz
    # is as loud but off the lattice
    x = rng.standard_normal(t.size) + 0.05 * np.cos(2 * np.pi * 73.9 * t) + 0.05 * np.cos(2 * np.pi * 34.3 * t)
    x += 0.05 * np.cos(2 * np.pi * 48.3 * t)            # a second lattice line: presence needs 2 teeth
    s = {"combs": {"H1": (dict(name="g", spacing=0.1, fmax=200.0, lattice=(22.7, 25.6), select="significant"),)},
         "exclude": {"H1": ()}}
    c = COMPONENT(s).fit(Segment(x, FS, 1e9, "H1", "synthetic")).combs[0]
    assert c.present and list(np.round(c.k * 0.1, 1)) == [48.3, 73.9]   # only the significant lattice teeth


def test_save_load_roundtrip(tmp_path):
    mask = (Interval(1e9 + 100, 1e9 + 104),)
    seg, _ = _synthetic(masks=mask)
    event = Event("synthetic", 1e9 + 102, {"H1": seg})
    dec = refine(event, [COMPONENT(_settings())], max_passes=1)
    assert dec.states["comb"]["H1"].combs[0].present
    p = tmp_path / "run.pkl"
    dec.save(p)
    back = Decomposition.load(p)
    assert type(back.components[0]) is CombComponent
    assert back.components[0].settings == dec.components[0].settings
    _assert_states_identical(dec.states["comb"]["H1"], back.states["comb"]["H1"])
    np.testing.assert_array_equal(back.templates["comb"]["H1"], dec.templates["comb"]["H1"])
    np.testing.assert_array_equal(back.residual("H1"), dec.residual("H1"))
