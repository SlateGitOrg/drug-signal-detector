"""DuMouchel's Gamma-Poisson Shrinker.

Model: for a pair with expected count ``E`` the observed count is ``n ~ Poisson(E * lambda)`` and
the relative reporting rate ``lambda`` has a two-component gamma-mixture prior
``P * Gamma(a1, b1) + (1 - P) * Gamma(a2, b2)`` (shape, rate). Each component's marginal for ``n``
is negative binomial, the posterior is again a gamma mixture, and EBGM, EB05 and EB95 follow from
it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import digamma, expit, gammainc, gammaincinv, gammaln, logit, logsumexp

LOG_BOUNDS = (-5.0, 8.0)
LOGIT_BOUNDS = (-8.0, 8.0)

# Deterministic starting points (a1, b1, a2, b2, P) for the marginal-likelihood fit.
STARTS: tuple[tuple[float, float, float, float, float], ...] = (
    (0.2, 0.1, 2.0, 4.0, 1 / 3),
    (2.0, 2.0, 10.0, 2.0, 0.9),
    (50.0, 50.0, 5.0, 1.0, 0.95),
    (1.0, 1.0, 1.0, 0.2, 0.5),
    (100.0, 100.0, 20.0, 4.0, 0.98),
    (5.0, 5.0, 50.0, 10.0, 0.5),
    (0.5, 0.5, 8.0, 1.0, 0.7),
    (20.0, 20.0, 2.0, 0.5, 0.9),
)


@dataclass(frozen=True)
class Prior:
    """Two-component gamma mixture prior over the reporting rate (rate parameterisation)."""

    alpha1: float
    beta1: float
    alpha2: float
    beta2: float
    p: float

    def components(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return (self.alpha1, self.beta1), (self.alpha2, self.beta2)

    def mean(self) -> float:
        return self.p * self.alpha1 / self.beta1 + (1 - self.p) * self.alpha2 / self.beta2


@dataclass(frozen=True)
class FitResult:
    prior: Prior
    loglik: float
    n_pairs: int
    converged: bool


def _nb_logpmf(n: np.ndarray, e: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """log P(n) when n ~ Poisson(E * lambda) and lambda ~ Gamma(alpha, rate=beta)."""
    return (
        gammaln(alpha + n)
        - gammaln(alpha)
        - gammaln(n + 1)
        + alpha * (np.log(beta) - np.log(beta + e))
        + n * (np.log(e) - np.log(beta + e))
    )


def _component_logs(n: np.ndarray, e: np.ndarray, prior: Prior) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    e = np.asarray(e, dtype=float)
    return np.stack(
        [
            np.log(prior.p) + _nb_logpmf(n, e, prior.alpha1, prior.beta1),
            np.log1p(-prior.p) + _nb_logpmf(n, e, prior.alpha2, prior.beta2),
        ]
    )


def log_marginal(n: np.ndarray, e: np.ndarray, prior: Prior) -> np.ndarray:
    """Per-pair log marginal likelihood of the observed counts under the prior."""
    return logsumexp(_component_logs(n, e, prior), axis=0)


def _unpack(theta: np.ndarray) -> Prior:
    a1, b1, a2, b2 = np.exp(theta[:4])
    return Prior(float(a1), float(b1), float(a2), float(b2), float(expit(theta[4])))


def _pack(start: tuple[float, float, float, float, float]) -> np.ndarray:
    a1, b1, a2, b2, p = start
    return np.array([np.log(a1), np.log(b1), np.log(a2), np.log(b2), logit(p)])


def fit_prior(
    n: np.ndarray,
    e: np.ndarray,
    starts: tuple[tuple[float, float, float, float, float], ...] = STARTS,
) -> FitResult:
    """Maximise the mixture marginal likelihood over (log a1, log b1, log a2, log b2, logit P).

    Every start is run with L-BFGS-B inside fixed bounds and the best optimum is kept. The two
    components are returned ordered by mean so the result does not depend on label switching.
    """
    n = np.asarray(n, dtype=float)
    e = np.asarray(e, dtype=float)
    keep = e > 0
    n, e = n[keep], e[keep]

    def objective(theta: np.ndarray) -> float:
        return -float(log_marginal(n, e, _unpack(theta)).sum())

    bounds = [LOG_BOUNDS] * 4 + [LOGIT_BOUNDS]
    best = None
    for start in starts:
        res = minimize(objective, _pack(start), method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    prior = _unpack(best.x)
    if prior.alpha1 / prior.beta1 > prior.alpha2 / prior.beta2:
        prior = Prior(prior.alpha2, prior.beta2, prior.alpha1, prior.beta1, 1 - prior.p)
    return FitResult(prior, -float(best.fun), int(n.size), bool(best.success))


def posterior_weight(n: np.ndarray, e: np.ndarray, prior: Prior) -> np.ndarray:
    """Posterior probability that the pair belongs to the first mixture component."""
    logs = _component_logs(n, e, prior)
    return np.exp(logs[0] - logsumexp(logs, axis=0))


def ebgm(n: np.ndarray, e: np.ndarray, prior: Prior) -> np.ndarray:
    """Geometric mean of the posterior: exp(E[log lambda | n])."""
    n = np.asarray(n, dtype=float)
    e = np.asarray(e, dtype=float)
    q = posterior_weight(n, e, prior)
    log1 = digamma(prior.alpha1 + n) - np.log(prior.beta1 + e)
    log2 = digamma(prior.alpha2 + n) - np.log(prior.beta2 + e)
    return np.exp(q * log1 + (1 - q) * log2)


def _mixture_cdf(x: float, n: float, e: float, q: float, prior: Prior) -> float:
    return q * float(gammainc(prior.alpha1 + n, (prior.beta1 + e) * x)) + (1 - q) * float(
        gammainc(prior.alpha2 + n, (prior.beta2 + e) * x)
    )


def posterior_cdf(x: float, n: float, e: float, prior: Prior) -> float:
    """P(lambda <= x | n, E) under the posterior gamma mixture."""
    q = float(posterior_weight(np.array([n]), np.array([e]), prior)[0])
    return _mixture_cdf(x, n, e, q, prior)


def _quantile(prob: float, n: float, e: float, q: float, prior: Prior) -> float:
    """Posterior mixture quantile by root-finding on the mixture CDF.

    A mixture CDF lies between its components' CDFs, so the quantile is bracketed by the two
    component quantiles.
    """
    q1 = float(gammaincinv(prior.alpha1 + n, prob)) / (prior.beta1 + e)
    q2 = float(gammaincinv(prior.alpha2 + n, prob)) / (prior.beta2 + e)
    lo, hi = min(q1, q2), max(q1, q2)
    if hi - lo <= 1e-12 * max(hi, 1e-300):
        return lo

    def f(x: float) -> float:
        return _mixture_cdf(x, n, e, q, prior) - prob

    if f(lo) >= 0:
        return lo
    if f(hi) <= 0:
        return hi
    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12))


def posterior_quantile(prob: float, n: float, e: float, prior: Prior) -> float:
    """Quantile of the posterior mixture for one pair (EB05 is ``prob=0.05``)."""
    q = float(posterior_weight(np.array([n]), np.array([e]), prior)[0])
    return _quantile(prob, n, e, q, prior)


def eb_interval(
    n: np.ndarray, e: np.ndarray, prior: Prior, lower: float = 0.05, upper: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    """EB05 and EB95 for arrays of counts."""
    n = np.asarray(n, dtype=float)
    e = np.asarray(e, dtype=float)
    weights = posterior_weight(n, e, prior)
    lo = np.empty(n.size)
    hi = np.empty(n.size)
    for i in range(n.size):
        lo[i] = _quantile(lower, n[i], e[i], weights[i], prior)
        hi[i] = _quantile(upper, n[i], e[i], weights[i], prior)
    return lo, hi
