import numpy as np
import pytest

from overtone.modulation import coupling_gate

FS, DUR = 4.0, 1200.0
T = np.arange(0, DUR, 1 / FS)
N = len(T)

# Expected statistic vs null (circular complex noise, E|n|^2 = sigma^2 = 1):
#   null: the statistic is |projection of noise onto K = 3 complex columns|^2,
#     mean 3 sigma^2 = 3, 99th percentile of Gamma(3) ~ 6.6 sigma^2.
#   signal: |A|^2 c^2 sum(g^2) = |A|^2 c^2 N rms^2 = 50^2 * 4800 * (0.005)^2 = 300
#     for c = 1, A = 50, i.e. ~45x the null 99th percentile.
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
    # Per-test false-pass probability <= alpha = 0.01 (permutation p-value),
    # so the count over 20 seeds is <= Binomial(20, 0.01); P(count >= 3) = 0.001.
    ok = np.ones(N, bool)
    fails = sum(coupling_gate(T, *make(s, 0.0), ok).passed for s in range(100, 120))
    assert fails <= 2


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
