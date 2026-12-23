"""Is the block-to-block variation of comb teeth common (one complex gain g_b, or a common time shift tau_b)?"""
import numpy as np, pickle, sys
from cl import *
for name in sys.argv[1:]:
    r = pickle.load(open(SCR / f"drift_{name}_16.pkl", "rb"))
    A, a0, nb, ks, D = r["A"], r["a0"], r["noise_b"], r["ks"], r["D"]
    fk = r["f"]
    X = A / a0                                  # per-tooth relative complex amplitude per block
    w = np.abs(a0) ** 2 / nb                    # SNR^2 per block per tooth
    tot = np.sum(w * np.abs(X - 1) ** 2) ; noise = np.sum(np.ones_like(w))  # expected noise contribution: E|n/a0|^2 w = 1
    # (1) common complex gain per block
    g = np.sum(w * X, 1) / np.sum(w, 1)
    r1 = np.sum(w * np.abs(X - g[:, None]) ** 2)
    # (2) common time shift (phase prop. to frequency) + common real gain per block
    r2 = 0; taus = []
    for b in range(len(X)):
        best = None
        for tau in np.linspace(-0.02, 0.02, 2001):
            Y = X[b] * np.exp(-2j * np.pi * fk * tau)
            gr = np.sum(w[b] * np.real(Y)) / np.sum(w[b])
            v = np.sum(w[b] * np.abs(Y - gr) ** 2)
            if best is None or v < best[0]: best = (v, tau, gr)
        r2 += best[0]; taus.append(best[1])
    n = X.size
    print(f"{name}: weighted chi2 of block deviations: total {tot:.0f} (noise expectation ~{n}); after common complex gain {r1:.0f} (dof lost {2*len(X)}); after common delay+gain {r2:.0f}")
    print("   |g_b|:", np.round(np.abs(g), 2), " arg g_b:", np.round(np.angle(g), 2))
    print("   tau_b [ms]:", np.round(1e3 * np.array(taus), 2))
    # pairwise correlation of |X| across teeth vs noise
    M = np.abs(X); C = np.corrcoef(M.T); iu = np.triu_indices(len(ks), 1)
    print("   mean pairwise corr of block amplitudes across teeth:", round(np.nanmean(C[iu]), 2))
