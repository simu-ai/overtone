import numpy as np
import pytest

from overtone.modulation import coupling_gate

FS, DUR = 4.0, 1200.0
T = np.arange(0, DUR, 1 / FS)
N = len(T)

# Expected statistic vs null (circular complex noise, E|n|^2 = sigma^2 = 1):
#   null: the statistic is |projection of noise onto K = 3 complex columns|^2,
#     mean 3 sigma^2 = 3, 99th percentile of Gamma(3) = 8.41 sigma^2 (the
#     shift-null p-value is empirical; this is the scale it compares against).
#   signal: |A|^2 c^2 sum(g^2) = |A|^2 c^2 N rms^2 = 50^2 * 4800 * (0.005)^2 = 300
#     for c = 1, A = 50, i.e. ~35x the null 99th percentile.
#   g here is band-limited to 0.05 Hz: L_g ~ 10 s, so 2 L_g / T ~ 0.02 < alpha
#     = 0.05 and the smallest attainable p (1/201 = 0.005) is below alpha.
#   coupling error: per real component sigma/sqrt(2) / (|A| sqrt(N) rms)
#     = 0.707 / (50 * 69.3 * 0.005) = 0.041, so 0.2 is ~5 sigma.
A, SIGMA, RMS = 50.0, 1.0, 0.005


def make(seed, c, amp=A):
    rng = np.random.default_rng(seed)
    spec = rng.normal(size=N // 2 + 1) + 1j * rng.normal(size=N // 2 + 1)
    spec[np.fft.rfftfreq(N, 1 / FS) > 0.05] = 0
    spec[0] = 0
    g = np.fft.irfft(spec, N)
    g *= RMS / g.std()
    noise = SIGMA * (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
    phase = np.exp(1j * rng.uniform(0, 2 * np.pi))
    return amp * phase * (1 + c * g) + noise, g


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_coupled_line_passes(seed):
    z, g = make(seed, 1.0)
    r = coupling_gate(T, z, g, np.ones(N, bool))
    assert r.passed, r
    assert abs(r.coupling - 1) < 0.2


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_uncoupled_line_fails(seed):
    z, g = make(seed, 0.0)
    assert not coupling_gate(T, z, g, np.ones(N, bool)).passed


def test_uncoupled_false_pass_rate():
    # Per-test false-pass probability <= alpha = 0.05 (shift-null p-value with
    # the full circular group, valid for any g), so the count over 20 seeds is
    # stochastically <= Binomial(20, 0.05); P(count >= 6) = 3e-4 < 1e-3.
    ok = np.ones(N, bool)
    fails = sum(coupling_gate(T, *make(s, 0.0), ok).passed for s in range(100, 120))
    assert fails <= 5


def _slow_h0(seed, dur=1200.0, fc=0.03):
    # z independent of g; g slow (low-passed at fc); envelope drifts beyond a
    # quadratic (quartic Legendre-like polynomial + slow sinusoid).
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / FS)
    n = len(t)
    spec = rng.normal(size=n // 2 + 1) + 1j * rng.normal(size=n // 2 + 1)
    spec[np.fft.rfftfreq(n, 1 / FS) > fc] = 0
    spec[0] = 0
    g = np.fft.irfft(spec, n)
    g *= RMS / g.std()
    x = 2 * t / dur - 1
    env = A * (1 + 0.1 * (x**4 - x**3) + 0.05 * np.sin(2 * np.pi * t / 700 + rng.uniform(0, 6.3)))
    noise = SIGMA * (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    return t, env * np.exp(1j * rng.uniform(0, 2 * np.pi)) + noise, g


def test_h0_calibration_slow_g_with_envelope_drift():
    # Under H0 the full-circular-group null is valid, so each gate false-passes
    # with probability <= alpha = 0.05 (cv_gain > 0 only lowers it). Over 40
    # seeds count ~ Binomial(40, 0.05); P(count >= 8) = 7.1e-4 <= 1e-3.
    res = []
    for seed in range(200, 240):
        t, z, g = _slow_h0(seed)
        res.append(coupling_gate(t, z, g, np.ones(len(t), bool)))
    assert sum(r.passed for r in res) <= 7
    # the gate must actually be evaluating (not refusing) in this regime
    assert sum(r.reason == "" for r in res) >= 30


def test_refuses_when_g_too_slow_for_alpha():
    t, z, g = _slow_h0(0, fc=0.004)
    r = coupling_gate(t, z, g, np.ones(len(t), bool))
    assert not r.passed and "independent shifts" in r.reason


def test_too_few_usable_samples():
    z, g = make(0, 1.0)
    ok = np.zeros(N, bool)
    ok[:5] = True
    r = coupling_gate(T, z, g, ok)
    assert not r.passed and "too few usable" in r.reason


def test_input_validation():
    z, g = make(0, 1.0)
    ok = np.ones(N, bool)
    with pytest.raises(ValueError):
        coupling_gate(T, z[:-1], g, ok)
    with pytest.raises(ValueError):
        coupling_gate(T, z, np.where(np.arange(N) == 5, np.nan, g), ok)
    tt = T.copy()
    tt[100:] += 0.5
    with pytest.raises(ValueError):
        coupling_gate(tt, z, g, ok)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_complex_coupling_recovered(seed):
    c = 0.9 * np.exp(1.2j)
    z, g = make(seed, c)
    r = coupling_gate(T, z, g, np.ones(N, bool))
    assert r.passed
    assert abs(np.angle(r.coupling / c)) < 0.2


def test_short_segment():
    z, g = make(0, 1.0)
    n = int(64 * FS)
    r = coupling_gate(T[:n], z[:n], g[:n], np.ones(n, bool))
    assert r.passed is False and "too short" in r.reason


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ok_mask_respected(seed):
    z, g = make(seed, 1.0)
    ok = np.ones(N, bool)
    ok[2000:2100] = False
    z1, z2 = z.copy(), z.copy()
    z1[2000:2100] = 0
    z2[2000:2100] = 1e9 * (1 + 1j)
    assert coupling_gate(T, z1, g, ok) == coupling_gate(T, z2, g, ok)
