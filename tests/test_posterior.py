"""Posterior machinery: sampler, autocorrelation time, effective-sample-size correction."""

import numpy as np

from spxvix.surrogate.posterior import autocorr_time, ensemble_sample, lag1_corr


def test_stretch_sampler_recovers_correlated_gaussian():
    mu = np.array([1.0, -2.0, 0.5])
    A = np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.3], [0.0, 0.3, 0.5]])
    P = np.linalg.inv(A)
    lp = lambda x: -0.5 * (x - mu) @ P @ (x - mu)  # noqa: E731
    p0 = mu + 0.1 * np.random.default_rng(1).standard_normal((32, 3))
    ch = ensemble_sample(lp, p0, n_steps=2500, burn=500, seed=2)
    assert 0.2 < ch.acceptance < 0.8
    se = np.sqrt(np.diag(A) * ch.tau_int.max() / len(ch.samples))
    assert np.all(np.abs(ch.samples.mean(0) - mu) < 5 * se)
    assert np.allclose(np.cov(ch.samples.T), A, atol=0.12)


def test_autocorr_time_of_iid_is_one_and_of_ar1_matches_theory():
    rng = np.random.default_rng(0)
    assert abs(autocorr_time(rng.standard_normal((20000, 8))) - 1.0) < 0.15
    phi, x = 0.8, np.zeros((20000, 8))
    for t in range(1, len(x)):
        x[t] = phi * x[t - 1] + rng.standard_normal(8)
    assert abs(autocorr_time(x) - (1 + phi) / (1 - phi)) < 1.0      # theory: 9


def test_lag1_corr_pools_within_expiry_only():
    rng = np.random.default_rng(0)
    phi, n = 0.9, 400
    r = np.zeros(2 * n)
    for t in range(1, n):                       # two independent AR(1) "expiries"
        r[t] = phi * r[t - 1] + rng.standard_normal()
        r[n + t] = phi * r[n + t - 1] + rng.standard_normal()
    group = np.repeat([0, 1], n)
    order = np.tile(np.arange(n), 2)
    perm = rng.permutation(2 * n)                # input order must not matter
    assert abs(lag1_corr(r[perm], group[perm], order[perm]) - phi) < 0.05
    assert lag1_corr(rng.standard_normal(500), np.zeros(500), np.arange(500)) < 0.1
