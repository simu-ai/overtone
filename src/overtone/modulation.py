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


def coupling_gate(
    t: np.ndarray,
    z: np.ndarray,
    g: np.ndarray,
    ok: np.ndarray,
    envelope_order: int = 2,
    min_shift: float = 300.0,
    n_shifts: int = 200,
    n_folds: int = 5,
    block: float = 16.0,
    alpha: float = 0.01,
) -> GateResult:
    """Fit z ~ a(t) (1 + c g(t)) and test c against a time-shifted-g null.

    ``a`` is a complex Legendre polynomial of ``envelope_order``. The statistic
    is the RSS reduction from adding c; the null circularly shifts g by
    ``n_shifts`` offsets drawn from [min_shift, T - min_shift]. A blocked
    K-fold cross-validated gain must also be positive.
    """
    t = np.asarray(t, float)
    ok = np.asarray(ok, bool)
    T = float(t[-1] - t[0])
    if T < 2 * min_shift + block:
        return GateResult(0j, 1.0, 0.0, False, "segment too short for the time-shift null")

    dt = float(np.median(np.diff(t)))
    x = 2.0 * (t - t[0]) / T - 1.0
    P_all = legendre.legvander(x, envelope_order).astype(complex)
    g = np.asarray(g, float)

    Pk, zk, gk = P_all[ok], np.asarray(z)[ok], g[ok]
    if len(zk) <= 2 * (envelope_order + 1):
        return GateResult(0j, 1.0, 0.0, False, "too few usable samples")

    # Joint fit; b(t) ~ c a(t), so c is the projection of b on a over samples.
    coef = _fit(Pk, gk, zk, True)
    K = envelope_order + 1
    a_vec, b_vec = Pk @ coef[:K], Pk @ coef[K:]
    denom = np.vdot(a_vec, a_vec).real
    coupling = complex(np.vdot(a_vec, b_vec) / denom) if denom > 0 else 0j

    # Observed statistic and shifted-g null, sharing one code path.
    r0 = zk - Pk @ _fit(Pk, gk, zk, False)
    stat = _rss_reduction(Pk, r0, gk[None, :])[0]
    rng = np.random.default_rng(0)
    shifts = np.round(rng.uniform(min_shift, T - min_shift, n_shifts) / dt).astype(int)
    idx = (np.arange(len(g))[None, :] - shifts[:, None]) % len(g)  # np.roll(g, s)
    null = _rss_reduction(Pk, r0, g[idx][:, ok])
    p_value = float((1 + np.sum(null >= stat)) / (1 + n_shifts))

    # Blocked cross-validation.
    ok_idx = np.flatnonzero(ok)
    blk = np.floor((t[ok_idx] - t[0]) / block).astype(int)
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
