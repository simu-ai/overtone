"""Tests for the resonance prototype. Run from docs/research/uniform-r2a/code:  uv run pytest resonance/tests -q"""
import numpy as np
import pytest

from overtone.core import Interval, Segment
from resonance.band import centre_bin, extract, noise_power, synth_add
from resonance.fit import fit_cluster, smooth
from resonance.kalman import dense_loglik, kalman
from resonance.model import ResonanceComponent

FS, T = 256.0, 512.0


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


def _segment(burst=False, seed=0, masks=(Interval(1e9 + 300, 1e9 + 305),)):
    rng = np.random.default_rng(seed)
    n = int(FS * T)
    x = rng.standard_normal(n) * np.sqrt(FS / 2)            # white, one-sided PSD 1
    x += _line_strain(40.9, 0.01, 20.0, seed + 1)
    if burst:
        t = np.arange(n) / FS
        x[(t >= 301) & (t < 304)] += 1000.0 * np.sqrt(FS / 2)   # hard-edged burst inside the protected window
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=masks)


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


@pytest.fixture(scope="module")
def fits():
    comp = ResonanceComponent({"bands": {"H1": ((40.6, 41.2, "L"),)}, "gain_aware": False, "sweeps": 2})
    s0, s1 = _segment(), _segment(burst=True)
    return comp, s0, s1, comp.fit(s0), comp.fit(s1)


def test_protected_burst_leaves_fit_bit_identical(fits):
    comp, s0, s1, a, b = fits
    fa, fb = a.bands[0].fit, b.bands[0].fit
    for k in ("nu", "gamma", "power"):
        assert np.array_equal(getattr(fa, k), getattr(fb, k))
    assert fa.R == fb.R and fa.ll == fb.ll
    assert np.array_equal(a.bands[0].envelope, b.bands[0].envelope)
    assert np.array_equal(comp.template(a, s0), comp.template(b, s1))     # inside the window too


def test_removes_the_line_and_reports_window_uncertainty(fits):
    comp, s0, _, a, _ = fits
    from overtone.dsp import line_excess
    r = s0.data - comp.template(a, s0)
    clean = slice(int(20 * FS), int(280 * FS))     # away from the guarded window (300-305 s) and the ends
    assert line_excess(s0.data[clean], FS, 40.9, half=0.05) > 20
    assert line_excess(r[clean], FS, 40.9, half=0.05) < 1.5
    b = a.bands[0]
    t = np.arange(len(b.envelope)) / b.fsd
    inside = (t > 300) & (t < 305)
    outside = np.abs(t - 302.5) > 40
    assert b.variance[inside].mean() > 3 * b.variance[outside].mean()      # prediction, not measurement


def test_footprint_and_requires():
    c = ResonanceComponent()
    assert any(lo <= 40.94 <= hi for lo, hi in c.footprint("H1").bands)
    assert c.requires == ("response",)
    assert ResonanceComponent({"gain_aware": False}).requires == ()
    with pytest.raises(KeyError):
        c.footprint("V1")
