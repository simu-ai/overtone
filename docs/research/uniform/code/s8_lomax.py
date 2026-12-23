import numpy as np
from scipy.optimize import minimize_scalar


def lomax_ll(x, alpha):
    """Mean-one Lomax: |z|^2 of a complex Student-t (Gaussian scale mixture with inverse-gamma scale)."""
    b = alpha - 1
    return np.sum(np.log(alpha) + alpha * np.log(b) - (alpha + 1) * np.log(b + x))


def fit_lomax(x):
    """ML alpha and the log-likelihood gain over Exp(1)."""
    r = minimize_scalar(lambda la: -lomax_ll(x, np.exp(la) + 1), bounds=(np.log(0.05), np.log(1e5)), method="bounded")
    a = np.exp(r.x) + 1
    return a, lomax_ll(x, a) - np.sum(-x)
