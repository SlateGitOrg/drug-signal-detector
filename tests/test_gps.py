import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from drug_signal_detector import gps

PRIOR = gps.Prior(0.2, 0.1, 2.0, 4.0, 1 / 3)


def arr(x):
    return np.array([float(x)])


@pytest.mark.parametrize(
    ("n", "e", "expected_ebgm", "expected_eb05"),
    [(1, 0.05, 1.999, 0.260), (20, 4.0, 4.801, 3.262)],
)
def test_posterior_reference_values(n, e, expected_ebgm, expected_eb05):
    assert float(gps.ebgm(arr(n), arr(e), PRIOR)[0]) == pytest.approx(expected_ebgm, abs=1e-3)
    assert gps.posterior_quantile(0.05, n, e, PRIOR) == pytest.approx(expected_eb05, abs=1e-3)


@pytest.mark.parametrize(("n", "e"), [(1, 0.05), (20, 4.0), (3, 0.4), (6, 1.5)])
def test_eb05_matches_monte_carlo_posterior_draws(n, e):
    rng = np.random.default_rng(2024)
    draws = 200_000
    q = float(gps.posterior_weight(arr(n), arr(e), PRIOR)[0])
    first = rng.random(draws) < q
    sample = np.where(
        first,
        rng.gamma(PRIOR.alpha1 + n, 1 / (PRIOR.beta1 + e), draws),
        rng.gamma(PRIOR.alpha2 + n, 1 / (PRIOR.beta2 + e), draws),
    )
    assert gps.posterior_quantile(0.05, n, e, PRIOR) == pytest.approx(
        np.quantile(sample, 0.05), rel=0.01
    )
    assert gps.posterior_quantile(0.95, n, e, PRIOR) == pytest.approx(
        np.quantile(sample, 0.95), rel=0.01
    )


def test_quantile_solves_the_mixture_cdf():
    for p in (0.05, 0.5, 0.95):
        x = gps.posterior_quantile(p, 7, 1.3, PRIOR)
        assert gps.posterior_cdf(x, 7, 1.3, PRIOR) == pytest.approx(p, abs=1e-9)


def test_prior_fit_reaches_the_true_likelihood():
    rng = np.random.default_rng(7)
    size = 2000
    e = rng.uniform(0.5, 5.0, size)
    first = rng.random(size) < PRIOR.p
    lam = np.where(
        first,
        rng.gamma(PRIOR.alpha1, 1 / PRIOR.beta1, size),
        rng.gamma(PRIOR.alpha2, 1 / PRIOR.beta2, size),
    )
    n = rng.poisson(e * lam)
    fit = gps.fit_prior(n, e)
    true_ll = float(gps.log_marginal(n, e, PRIOR).sum())
    assert fit.loglik >= true_ll - 1
    assert fit.converged and fit.n_pairs == size
    assert fit.prior.alpha1 / fit.prior.beta1 <= fit.prior.alpha2 / fit.prior.beta2


def test_fit_is_deterministic():
    rng = np.random.default_rng(3)
    e = rng.uniform(0.2, 3.0, 400)
    n = rng.poisson(e * rng.gamma(4, 0.25, 400))
    assert gps.fit_prior(n, e) == gps.fit_prior(n, e)


def test_shrinkage_pulls_small_counts_toward_the_prior():
    prior = gps.Prior(50.0, 50.0, 5.0, 1.0, 0.97)
    small = float(gps.ebgm(arr(3), arr(0.4), prior)[0])
    large = float(gps.ebgm(arr(300), arr(40.0), prior)[0])
    assert 3 / 0.4 == 7.5 and small < 2.0 < large
    assert large == pytest.approx(300 / 40.0, rel=0.1)


def test_large_counts_approach_the_raw_ratio():
    assert float(gps.ebgm(arr(5000), arr(1000.0), PRIOR)[0]) == pytest.approx(5.0, rel=0.01)


def test_posterior_weight_is_a_probability():
    n = np.array([0, 1, 5, 50, 500])
    e = np.array([0.1, 1.0, 2.0, 10.0, 90.0])
    w = gps.posterior_weight(n, e, PRIOR)
    assert ((0 <= w) & (w <= 1)).all()


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 300), st.floats(0.05, 100.0))
def test_interval_brackets_the_geometric_mean(n, e):
    lo, hi = gps.eb_interval(arr(n), arr(e), PRIOR)
    mid = float(gps.ebgm(arr(n), arr(e), PRIOR)[0])
    assert 0 < lo[0] <= mid * (1 + 1e-9) and mid <= hi[0] * (1 + 1e-9)
