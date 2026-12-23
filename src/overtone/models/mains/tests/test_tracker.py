import numpy as np

from overtone.models.mains.tracker import track_mains, state_space
from overtone.models.mains.witness import line_excess


def test_recovers_synthetic_wobble():
    rng = np.random.default_rng(1)
    fs, T = 512, 64
    N = fs * T
    t = np.arange(N) / fs
    A, Q = state_space(13e-3, 21.0, 1 / fs)
    L = np.linalg.cholesky(Q + 1e-30 * np.eye(3))
    s = np.array([0.3, 0.01, 0.0])
    S = np.empty((N, 3))
    for k in range(N):
        S[k] = s
        s = A @ s + L @ rng.standard_normal(3)
    phi = S[:, 0]
    amps = {1: (3.0, 0.4), 2: (0.2, -1.0), 3: (0.8, 2.0)}
    x = rng.standard_normal(N)
    for n, (a, th) in amps.items():
        x += a * np.cos(n * (2 * np.pi * 60 * t + phi) + th)

    tr = track_mains(x, fs)
    u = tr.params["use"]
    d = tr.phi[u] - np.interp(tr.t[u], t, phi)
    d -= d.mean()
    assert np.sqrt(np.mean(d**2)) < 0.02
    assert abs(np.abs(tr.coeffs[0, 0]) - 3.0) < 0.05

    k = slice(4 * fs, -4 * fs)
    after = line_excess((x - tr.template(t))[k], fs, 60.0)
    assert after < 2.0
