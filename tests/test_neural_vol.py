"""The neural volatility model must nest the quintic model exactly, and its gradients must be right."""

import numpy as np
import torch

from spxvix.data.black import implied_vol
from spxvix.models.forward_variance import ForwardVariance
from spxvix.models.neural_vol import DT, NeuralVol, iv_layer
from spxvix.models.quintic_ou import QuinticParams, price_spx, price_vix

THETA = np.array([-0.7, -0.1, np.log(1 / 52), np.log(0.01), np.log(0.214), np.log(0.227)])
PARAMS = QuinticParams(-0.7, -0.1, 1 / 52, (0.01, 1.0, 0.214, 0.227))
XI0 = ForwardVariance(np.array([0.05, 0.12, 0.3, 1.0]), np.array([0.03, 0.045, 0.04, 0.05]))


def test_polynomial_only_reproduces_quintic_vix_quadrature():
    """Different algebra (tabulated f + Gauss-Hermite vs polynomial moments), same numbers,
    including across a xi_0 knot inside the VIX window."""
    mod = NeuralVol(THETA, use_net=False)
    K = np.array([14.0, 18.0, 22.0, 30.0, 45.0])
    for T in (0.04, 0.1, 0.25):
        ref = price_vix(PARAMS, XI0, T, K, n_grid=1201)
        with torch.no_grad():
            fut, pr, _ = mod.vix(XI0, T, K)
        assert abs(float(fut) - ref.future) < 1e-5 * ref.future
        assert np.allclose(pr.numpy(), ref.price, rtol=1e-4, atol=1e-7)


def test_polynomial_only_reproduces_quintic_spx_prices():
    mod = NeuralVol(THETA, use_net=False)
    taus, ks = np.array([14, 60]) / 365, np.array([-0.2, -0.1, 0.0, 0.05])
    ref = price_spx(PARAMS, XI0, taus, ks, n_paths=100_000, seed=3)
    tt, kk = np.repeat(taus, len(ks)), np.tile(ks, len(taus))
    with torch.no_grad():
        p = torch.stack([mod.spx_prices(XI0, tt, kk, 25_000, 50 + i) for i in range(4)]).mean(0).numpy()
    iv = implied_vol(p, 1.0, np.exp(kk), tt, kk >= 0).reshape(ref.iv.shape)
    assert np.all(np.abs(iv - ref.iv) < 5 * np.sqrt(2) * ref.iv_stderr + 5e-4)


def test_network_starts_as_the_quintic():
    """Zero-initialised output layer: before training the neural model is the polynomial."""
    u = torch.linspace(-5, 5, 41, dtype=DT)
    with torch.no_grad():
        assert torch.equal(NeuralVol(THETA, use_net=True).f(u), NeuralVol(THETA, use_net=False).f(u))


def test_iv_layer_has_exact_value_and_gradient():
    from spxvix.data.black import black_price

    K, T = np.array([0.8, 0.95, 1.0, 1.1]), np.full(4, 0.2)
    is_call = K >= 1.0
    price = torch.tensor(black_price(1.0, K, T, np.array([0.35, 0.25, 0.2, 0.18]), is_call), dtype=DT, requires_grad=True)
    iv = iv_layer(price, torch.ones((), dtype=DT), K, T, is_call)
    assert np.allclose(iv.detach().numpy(), [0.35, 0.25, 0.2, 0.18], atol=1e-8)
    (g,) = torch.autograd.grad(iv.sum(), price)
    h = 1e-6
    fd = (implied_vol(price.detach().numpy() + h, 1.0, K, T, is_call)
          - implied_vol(price.detach().numpy() - h, 1.0, K, T, is_call)) / (2 * h)
    assert np.allclose(g.numpy(), fd, rtol=1e-4)


def test_gradients_flow_to_every_parameter_and_are_finite():
    """Back-propagation through the simulator, including Var X_0 = 0 at the first step."""
    mod = NeuralVol(THETA, use_net=True)
    tt, kk = np.full(3, 30 / 365), np.array([-0.1, 0.0, 0.05])
    loss = mod.spx_prices(XI0, tt, kk, 2048, 0).sum() + mod.vix(XI0, 0.1, [18.0, 25.0], n_grid=201)[1].sum()
    loss.backward()
    for name, p in mod.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert mod.net[0].weight.grad.abs().max() > 0 or mod.net[-1].weight.grad.abs().max() > 0
