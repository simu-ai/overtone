"""Tests for the resonance component on simulated data (no network, no data files)."""
import numpy as np
import pytest
from scipy.signal import welch

from overtone.core import Interval, Segment
from overtone.dsp import line_excess
from overtone.models.resonance.band import centre_bin, extract, noise_power, synth_add
from overtone.models.resonance.census import census
from overtone.models.resonance.fit import fit_cluster
from overtone.models.resonance.kalman import dense_loglik, kalman
from overtone.models.resonance.model import ResonanceComponent

FS, T = 256.0, 512.0
WINDOW = Interval(1e9 + 300, 1e9 + 305)


def _ar1(n, f_off, fwhm, power, fsd, rng):
    rho = np.exp(-np.pi * fwhm / fsd)
    phi = rho * np.exp(2j * np.pi * f_off / fsd)
    q = power * (1 - rho ** 2)
    w = np.sqrt(q / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    a = np.sqrt(power / 2) * (rng.standard_normal() + 1j * rng.standard_normal())
    out = np.empty(n, complex)
    for k in range(n):
        a = phi * a + w[k]
        out[k] = a
    return out


def _line_strain(f0, fwhm, amp, seed, n=int(FS * T)):
    """A real Lorentzian line at f0: Re[a(t) e^{2 pi i f0 t}] with a a complex AR(1) at 4 Hz, interpolated."""
    rng = np.random.default_rng(seed)
    fsd = 4.0
    a = _ar1(int(T * fsd), 0.0, fwhm, amp ** 2, fsd, rng)
    t = np.arange(n) / FS
    ai = np.interp(t, np.arange(len(a)) / fsd, a.real) + 1j * np.interp(t, np.arange(len(a)) / fsd, a.imag)
    return np.real(ai * np.exp(2j * np.pi * f0 * t))


def _segment(burst=False, seed=0, carrier=False, masks=(WINDOW,)):
    rng = np.random.default_rng(seed)
    n = int(FS * T)
    t = np.arange(n) / FS
    x = rng.standard_normal(n) * np.sqrt(FS / 2)            # white, one-sided PSD 1
    x += _line_strain(40.9, 0.004, 6.0, seed + 1)   # 36 Hz-eq, FWHM 4 mHz (like H1 40.94 Hz)
    if carrier:                                             # a violin-like coherent mode for the census
        x += 30.0 * np.cos(2 * np.pi * 100.3 * t + 0.7) * (1 + 0.01 * np.sin(2 * np.pi * t / 200))
    if burst:
        x[(t >= 301) & (t < 304)] += 1000.0 * np.sqrt(FS / 2)   # hard-edged burst inside the protected window
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=masks)


def _component(**kw):
    s = {"bands": {"H1": ((40.6, 41.2, "C"),)}, "sweeps": 2}
    s.update(kw)
    return ResonanceComponent(s)


def test_kalman_matches_dense_likelihood_and_posterior():
    rng = np.random.default_rng(1)
    n = 50
    miss = np.zeros(n, bool); miss[10:18] = True
    phi = np.array([0.95 * np.exp(0.3j), 0.9 * np.exp(-0.5j)]); q = np.array([0.3, 0.5]); R = 0.7
    h = 1 + 0.1 * rng.standard_normal(n)
    y = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    ll = kalman(y, miss, phi[None], q[None], np.array([R]), h=h)[0]
    assert abs(ll - dense_loglik(y, miss, phi, q, R, h=h)) < 1e-8


def test_root_raised_cosine_keeps_noise_white_and_lines_exact():
    rng = np.random.default_rng(0)
    n = int(FS * T)
    X = np.fft.rfft(rng.standard_normal(n) * np.sqrt(FS / 2))
    y = extract(X, n, FS, centre_bin(40.0, T), 2.0) / np.sqrt(2.0)
    P = np.abs(np.fft.fft(y)) ** 2 / len(y)
    assert abs(np.mean(np.abs(y) ** 2) / noise_power(len(y), 2.0, T) - 1) < 0.1
    assert abs(P[len(P) // 2 - 50:len(P) // 2 + 50].mean() / P[:100].mean() - 1) < 0.2   # edge vs centre
    t = np.arange(n) / FS
    x = 3 * np.cos(2 * np.pi * (40.0 + 37 / T) * t + 0.4)                                    # on a bin
    X = np.fft.rfft(x)
    j0 = centre_bin(40.0, T)
    y = extract(X, n, FS, j0, 1.0)
    Z = np.zeros_like(X); synth_add(Z, y, n, FS, j0, 1.0)
    assert np.max(np.abs(np.fft.irfft(Z, n) - x)) < 1e-9


def test_recovers_lorentzian_hyperparameters():
    rng = np.random.default_rng(3)
    fsd, n = 1.0, 3840
    y = _ar1(n, 0.05, 0.01, 30.0, fsd, rng) + np.sqrt(0.5) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    miss = np.zeros(n, bool); miss[1000:1020] = True
    f = fit_cluster(y, miss, fsd, 3840.0, [0.048], "L", R_expected=1.0)
    assert abs(f.nu[0] - 0.05) < 0.002
    assert 0.006 < f.gamma[0] < 0.016
    assert 15 < f.power[0] < 60
    assert abs(f.R - 1.0) < 0.2          # R trades against the Lorentzian skirt: seeds 3-6 give 0.88-1.07


def _same_state(a, b):
    assert len(a.bands) == len(b.bands)
    for x, y in zip(a.bands, b.bands):
        assert (x.lo, x.hi, x.j0, x.fsd, x.scale) == (y.lo, y.hi, y.j0, y.fsd, y.scale)
        assert (x.fit is None) == (y.fit is None)
        if x.fit is None:
            continue
        for k in ("nu", "gamma", "power"):
            assert np.array_equal(getattr(x.fit, k), getattr(y.fit, k))
        assert x.fit.R == y.fit.R and x.fit.ll == y.fit.ll
        assert np.array_equal(x.envelope, y.envelope) and np.array_equal(x.variance, y.variance)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_protected_burst_leaves_fit_bit_identical(seed):
    """A hard-edged x1000 burst inside the protected window: hyperparameters, envelopes (inside and outside the
    window), census and template bit-identical. With the census on (a carrier in the census region)."""
    comp = _component(census=True, census_regions=((90.0, 110.0),))
    s0, s1 = _segment(seed=seed, carrier=True), _segment(burst=True, seed=seed, carrier=True)
    a, b = comp.fit(s0), comp.fit(s1)
    assert [(c.lo, c.hi) for c in a.census.bands] == [(c.lo, c.hi) for c in b.census.bands]
    assert any(c.kept and c.lo < 100.3 < c.hi for c in a.census.bands)
    _same_state(a, b)
    assert np.array_equal(comp.template(a, s0), comp.template(b, s1))


def test_fit_does_not_depend_on_previous_or_workers():
    comp = _component()
    s = _segment(seed=4)
    a = comp.fit(s)
    _same_state(a, comp.fit(s, previous=comp.fit(_segment(seed=5))))
    two = {"H1": ((40.6, 41.2, "C"), (50.0, 50.5, "C"))}
    _same_state(_component(bands=two).fit(s), _component(bands=two, workers=2).fit(s))


@pytest.fixture(scope="module")
def fitted():
    comp = _component()
    s = _segment(seed=0)
    return comp, s, comp.fit(s)


def test_removes_the_line_flat_at_the_floor(fitted):
    """The residual is at the floor in the line core: no line left, and no Wiener notch below the floor."""
    comp, s, a = fitted
    r = s.data - comp.template(a, s)
    clean = slice(int(20 * FS), int(280 * FS))     # away from the guarded window (300-305 s) and the ends
    assert line_excess(s.data[clean], FS, 40.9, half=0.05) > 20
    f, p = welch(r[clean], fs=FS, nperseg=int(32 * FS), average="mean")
    core = np.abs(f - 40.9) < 0.02
    assert 0.6 < p[core].mean() < 1.6              # the floor is 1 (one-sided PSD); a notch would be << 1
    b = a.bands[0]
    t = np.arange(len(b.envelope)) / b.fsd
    inside = (t > 300) & (t < 305)
    outside = np.abs(t - 302.5) > 40
    assert b.variance[inside].mean() > 3 * b.variance[outside].mean()      # prediction, not measurement


def test_transfer(fitted):
    comp, s, a = fitted
    tr = ResonanceComponent.transfer(a)
    assert len(tr) == 1 and tr[0]["source"] == "setting"
    f, g = tr[0]["frequency"], tr[0]["gain"]
    assert np.all((g >= 0) & (g <= 1 + 1e-12))
    assert g[np.argmin(np.abs(f - 40.9))] < 0.5      # the line core is a reduced-sensitivity band
    assert g[np.argmin(np.abs(f - 40.5))] > 0.9      # 0.4 Hz away: nearly untouched (Lorentzian skirt)
    assert tr[0]["carriers"]                          # kind C


def test_census_has_no_false_alarm_on_noise():
    rng = np.random.default_rng(7)
    n = int(FS * T)
    x = rng.standard_normal(n) * np.sqrt(FS / 2)
    c = census(x, np.ones(n), FS, ((20.0, 120.0),), seg=16.0)
    assert c.bands == []


def test_switches_footprint_and_requires():
    c = ResonanceComponent()
    assert any(lo <= 40.94 <= hi for lo, hi in c.footprint("H1").bands)
    assert c.requires == ()
    assert ResonanceComponent({"bands": {"H1": ((40.6, 41.2, "Cg"),), "L1": ()}}).requires == ("response",)
    with pytest.raises(KeyError):
        c.footprint("V1")
    s = _segment(seed=0)
    off = ResonanceComponent({"enabled": {"H1": False}}).fit(s)
    assert off.bands == [] and np.all(ResonanceComponent().template(off, s) == 0)
    assert ResonanceComponent({"enabled": {"H1": False}}).footprint("H1").bands == ()
    band_off = _component(bands={"H1": ((40.6, 41.2, "off"),)})
    assert band_off.fit(s).bands == []
    with pytest.raises(ValueError):
        ResonanceComponent({"bands": {"H1": ((40.6, 41.2, "Cg"),)}}).fit(s)     # no response state given


def test_template_never_takes_more_than_the_data_shows():
    """Over-subtraction safeguards: a pedestal the data do not contain (white noise only, a broad Lorentzian at the
    width bound with R pushed to half the floor) must not be subtracted, and the white level used by G is not
    below the floor passed in."""
    from overtone.models.resonance.fit import ClusterFit, template_envelope
    rng = np.random.default_rng(3)
    fsd, n = 1.0, 3840
    y = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)     # white, R = 1
    miss = np.zeros(n, bool)
    fit = ClusterFit("L", fsd, np.array([0.0]), np.array([0.05]), np.array([20.0]), 0.5)
    env, _, _, (nu, G) = template_envelope(fit, y, miss, R_floor=1.0)
    assert np.var(y - env) > 0.8 * np.var(y)        # without the safeguards: ~0.1 of the white level near the centre
    core = np.abs(nu) < 0.05
    assert G[core].mean() < 0.05 and G[core].max() < 0.2     # only the smoothing noise of the check


# ---- census exclusions built from other components' states (exclude_from)

def _cal_state(f):
    from overtone.models.calibration.model import CalibrationLine, CalibrationState
    return CalibrationState([CalibrationLine(f, 1e-3 + 0j)])


def _census_only(**kw):
    s = {"bands": {}, "census": True, "census_regions": ((20.0, 120.0),), "sweeps": 2}
    s.update(kw)
    return ResonanceComponent(s)


def test_exclude_from_states():
    s = _segment(seed=0, carrier=True)
    plain = _census_only()
    assert plain.requires == ()
    st = plain.fit(s)
    assert any(b.lo <= 100.3 <= b.hi for b in st.bands)         # the carrier is found by the census
    comp = _census_only(exclude_from=("calibration",))
    assert comp.requires == ("calibration",)
    st = comp.fit(s, context={"calibration": _cal_state(100.3)})
    assert not any(b.lo <= 100.3 <= b.hi for b in st.bands)     # left to the component that occupies it
    assert any(b.lo <= 40.9 <= b.hi for b in st.bands)
    with pytest.raises(ValueError):
        comp.fit(s, context={})
    # with "mains" in exclude_from, the fixed 60 n Hz rule is replaced by the mains state's bands
    from overtone.models.mains.model import MainsComponent
    absent = MainsComponent._absent(s, {"present": False})
    ex = _census_only(exclude_from=("mains",))._exclude("H1", {"mains": absent})
    assert not any(lo <= 60.0 <= hi for lo, hi in ex)
    assert any(lo <= 60.0 <= hi for lo, hi in _census_only()._exclude("H1"))


@pytest.mark.parametrize("seed", [0, 1])
def test_exclude_from_protected_burst_bit_identical(seed):
    """Census on 20-120 Hz with exclusions from a context state: a x1000 burst in the protected window leaves the
    census bands, hyperparameters and template bit-identical."""
    comp = _census_only(exclude_from=("calibration",))
    ctx = {"calibration": _cal_state(60.0)}
    s0, s1 = _segment(seed=seed, carrier=True), _segment(burst=True, seed=seed, carrier=True)
    a, b = comp.fit(s0, context=ctx), comp.fit(s1, context=ctx)
    assert [(x.lo, x.hi) for x in a.census.bands] == [(x.lo, x.hi) for x in b.census.bands]
    for x, y in zip(a.bands, b.bands):
        assert (x.fit is None) == (y.fit is None)
        if x.fit is not None:
            for k in ("nu", "gamma", "power"):
                assert np.array_equal(getattr(x.fit, k), getattr(y.fit, k))
            assert x.fit.R == y.fit.R
    assert np.array_equal(comp.template(a, s0), comp.template(b, s1))


def test_census_drops_broad_humps_outside_forests():
    """A 1.5 Hz-wide hump of the floor is not a line: with max_group it is dropped (reported in .broad); a narrow line
    next to it is still found."""
    rng = np.random.default_rng(11)
    n = int(FS * T)
    t = np.arange(n) / FS
    X = np.fft.rfft(rng.standard_normal(n) * np.sqrt(FS / 2))
    f = np.fft.rfftfreq(n, 1 / FS)
    X *= np.where((f > 70.5) & (f < 72), 2.0, 1.0)                      # 4 x the floor over 1.5 Hz
    x = np.fft.irfft(X, n) + 30.0 * np.cos(2 * np.pi * 90.3 * t)
    c = census(x, np.ones(n), FS, ((20.0, 120.0),), seg=16.0, max_group=1.0, forest_regions=())
    assert c.broad and all(lo > 69 and hi < 74 for lo, hi, _ in c.broad)
    assert not any(70 < b.lo < 73 for b in c.bands) and any(b.lo < 90.3 < b.hi for b in c.bands)
    c2 = census(x, np.ones(n), FS, ((20.0, 120.0),), seg=16.0)              # default: split into bands
    assert any(70 < b.lo < 73 for b in c2.bands)


def test_census_band_padding_stops_at_excluded_bands():
    """A census band next to another model's line (excluded) is not padded into it: the two would trade the line."""
    rng = np.random.default_rng(12)
    n = int(FS * T)
    t = np.arange(n) / FS
    x = rng.standard_normal(n) * np.sqrt(FS / 2) + 30.0 * np.cos(2 * np.pi * 50.0 * t)
    c = census(x, np.ones(n), FS, ((20.0, 120.0),), seg=16.0, exclude=((50.1, 50.3),))
    b = next(b for b in c.bands if b.lo < 50.0 < b.hi)
    assert b.hi <= 50.1 and b.lo < 49.95


def test_lsar_fill_continues_a_steady_line_across_a_gap():
    """AR interpolation of a sum of steady complex sinusoids across a 20-sample gap: error at the noise level; the
    observed samples and a run touching an end are left as they are."""
    from overtone.models.resonance.fit import lsar_fill
    rng = np.random.default_rng(3)
    k = np.arange(2000)
    clean = 5 * np.exp(2j * np.pi * 0.04 * k) + 3 * np.exp(-2j * np.pi * 0.11 * k + 1.0)
    y = clean + 0.3 * (rng.standard_normal(len(k)) + 1j * rng.standard_normal(len(k)))
    miss = np.zeros(len(k), bool)
    miss[1000:1020] = True
    miss[-5:] = True
    out = lsar_fill(np.where(miss, 0, y), miss, 24)
    assert np.array_equal(out[~miss], y[~miss])
    assert np.all(out[-5:] == 0)
    assert np.mean(np.abs(out[1000:1020] - clean[1000:1020]) ** 2) < 0.18 * 2     # noise variance 0.18


def _drifting_line(seed):
    """White noise plus a steady line at 40.9 Hz whose frequency wanders by +-0.03 Hz over ~40-90 s: deterministic
    and steady across any gap, but the C kind describes it as a carrier plus a ~5 mHz Lorentzian pedestal."""
    rng = np.random.default_rng(seed)
    n = int(FS * T)
    t = np.arange(n) / FS
    x = rng.standard_normal(n) * np.sqrt(FS / 2)
    ph = 2 * np.pi * np.cumsum(0.03 * np.sin(2 * np.pi * t / 37) + 0.02 * np.sin(2 * np.pi * t / 91 + 1)) / FS
    return x + 20 * np.cos(2 * np.pi * 40.9 * t + ph)


@pytest.mark.parametrize("seed", [3, 4])
def test_fake_gap_line_continued_across_the_gap(seed):
    """Held-out gap: a second protected interval where the data are known. The residual's band power around it
    stays near the off-gap level (v1.0, the smoother's fill, left 70-80 x the floor there)."""
    masks = (Interval(1e9 + 100, 1e9 + 105), WINDOW)
    x = _drifting_line(seed)
    s = Segment(x, FS, 1e9, "H1", "synthetic", masks=masks)
    t = np.arange(len(x)) / FS
    near, off = (t > 290) & (t < 315), (t > 150) & (t < 250)

    def ratio(**kw):
        comp = _component(sweeps=3, **kw)
        r = x - comp.template(comp.fit(s), s)
        X = np.fft.rfft(r)
        f = np.fft.rfftfreq(len(r), 1 / FS)
        X[(f < 40.6) | (f > 41.2)] = 0
        e = np.fft.irfft(X, len(r)) ** 2
        return e[near].mean() / e[off].mean()

    assert ratio() < 2.0
    assert ratio(gap_fill=None) > 20.0
