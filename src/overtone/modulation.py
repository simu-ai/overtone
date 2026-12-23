"""Shared-cause gate: does a spectral line share a common multiplicative wobble?

Model-independent (like ``overtone.dsp``); models import from here, and this
module imports no model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import legendre


@dataclass(frozen=True)
class GateResult:
    coupling: complex
    p_value: float
    cv_gain: float
    passed: bool
    reason: str = ""


def _rss_reduction(P: np.ndarray, r0: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Reduction in RSS from adding the columns ``P * g`` (one row of G per g).

    ``r0`` is the residual of z after fitting P alone. The new columns are
    residualised against P, then the reduction is r0^H W (W^H W)^+ W^H r0,
    evaluated for all rows of G at once.
    """
    Ppinv = np.linalg.pinv(P)  # (K, n)
    W = P[None, :, :] * G[:, :, None]  # (S, n, K)
    W = W - P[None] @ (Ppinv[None] @ W)
    v = np.einsum("snk,n->sk", W.conj(), r0)
    M = np.einsum("snk,snl->skl", W.conj(), W)
    sol = np.linalg.pinv(M, rcond=1e-10, hermitian=True) @ v[:, :, None]
    return np.real(np.einsum("sk,sk->s", v.conj(), sol[:, :, 0]))


def _fit(P: np.ndarray, g: np.ndarray, z: np.ndarray, with_c: bool) -> np.ndarray:
    X = np.hstack([P, P * g[:, None]]) if with_c else P
    return np.linalg.lstsq(X, z, rcond=None)[0]


def _correlation_length(g: np.ndarray, ok: np.ndarray, dt: float) -> float:
    """Smallest lag (s) where |autocorrelation of g on ok samples| < 0.1."""
    gd = np.where(ok, g - g[ok].mean(), 0.0)
    n = len(gd)
    ac = np.fft.irfft(np.abs(np.fft.rfft(gd, 2 * n)) ** 2)[:n]
    if ac[0] <= 0:
        return n * dt
    below = np.flatnonzero(np.abs(ac / ac[0]) < 0.1)
    return float(below[0] * dt) if len(below) else n * dt


def coupling_gate(
    t: np.ndarray,
    z: np.ndarray,
    g: np.ndarray,
    ok: np.ndarray,
    envelope_order: int = 2,
    n_shifts: int = 200,
    n_folds: int = 5,
    block: float = 16.0,
    alpha: float = 0.05,
) -> GateResult:
    """Fit z ~ a(t) (1 + c g(t)) and test c against a circular-shift null.

    ``a`` is a complex Legendre polynomial of ``envelope_order``. The statistic
    is the RSS reduction from adding c; the null uses the full circular shift
    group of g (all non-zero shifts, or ``n_shifts`` of them drawn uniformly
    with a fixed rng). Because neighbouring shifts are correlated over the
    correlation length L_g of g, the smallest attainable p is ~2 L_g / T; if
    that is >= alpha the gate refuses. A blocked K-fold cross-validated gain
    (blocks of max(block, L_g)) must also be positive.
    """
    t, z, g, ok = (np.asarray(a) for a in (t, z, g, ok))
    ok = ok.astype(bool)
    if not (len(t) == len(z) == len(g) == len(ok)):
        raise ValueError("t, z, g, ok must have the same length")
    g = g.astype(float)
    if not np.all(np.isfinite(g)):
        raise ValueError("g must be finite")
    dt = float(np.median(np.diff(t)))
    if not np.allclose(np.diff(t), dt, rtol=1e-3, atol=0):
        raise ValueError("t must be uniformly sampled")
    T = float(t[-1] - t[0])
    if T < 8 * block:
        return GateResult(0j, 1.0, 0.0, False, "segment too short for the shift null")

    Pk_all = legendre.legvander(2.0 * (t - t[0]) / T - 1.0, envelope_order).astype(complex)
    Pk, zk, gk = Pk_all[ok], z[ok], g[ok]
    K = envelope_order + 1
    if len(zk) <= 2 * K:
        return GateResult(0j, 1.0, 0.0, False, "too few usable samples")

    L_g = _correlation_length(g, ok, dt)
    if 2 * L_g / T >= alpha:
        return GateResult(0j, 1.0, 0.0, False, "too few independent shifts for alpha")

    # Joint fit; b(t) ~ c a(t), so c is the projection of b on a over samples.
    coef = _fit(Pk, gk, zk, True)
    a_vec, b_vec = Pk @ coef[:K], Pk @ coef[K:]
    denom = np.vdot(a_vec, a_vec).real
    coupling = complex(np.vdot(a_vec, b_vec) / denom) if denom > 0 else 0j

    # Observed statistic and shifted-g null, sharing one code path.
    r0 = zk - Pk @ _fit(Pk, gk, zk, False)
    stat = _rss_reduction(Pk, r0, gk[None, :])[0]
    N = len(g)
    rng = np.random.default_rng(0)
    if N - 1 > n_shifts:
        shifts = rng.choice(np.arange(1, N), n_shifts, replace=False)
    else:
        shifts = np.arange(1, N)
    ok_idx = np.flatnonzero(ok)
    chunk = max(1, int(4e6 // (len(zk) * K)))  # bound the (S, n, K) work array
    null = np.concatenate([
        _rss_reduction(Pk, r0, g[(ok_idx[None, :] - shifts[i:i + chunk, None]) % N])
        for i in range(0, len(shifts), chunk)
    ])
    p_value = float((1 + np.sum(null >= stat)) / (1 + len(shifts)))

    # Blocked cross-validation.
    blk_len = max(block, L_g)
    blk = np.floor((t[ok_idx] - t[0]) / blk_len).astype(int)
    perm = np.random.default_rng(0).permutation(blk.max() + 1)
    fold = perm[blk] % n_folds
    sse0 = sse1 = 0.0
    for f in range(n_folds):
        te = fold == f
        if not te.any() or te.all():
            continue
        tr = ~te
        c0 = _fit(Pk[tr], gk[tr], zk[tr], False)
        c1 = _fit(Pk[tr], gk[tr], zk[tr], True)
        sse0 += np.sum(np.abs(zk[te] - Pk[te] @ c0) ** 2)
        X_te = np.hstack([Pk[te], Pk[te] * gk[te, None]])
        sse1 += np.sum(np.abs(zk[te] - X_te @ c1) ** 2)
    cv_gain = float((sse0 - sse1) / sse0) if sse0 > 0 else 0.0

    passed = bool(p_value < alpha and cv_gain > 0)
    return GateResult(coupling, p_value, cv_gain, passed)
