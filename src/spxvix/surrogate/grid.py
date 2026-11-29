"""The surrogate's fixed coordinates: maturity grid, moneyness grid, xi_0 knots.

Moneyness is standardised per sample and maturity: k = z * sqrt(w_atm(tau)), with
w_atm(tau) = int_0^tau xi_0 the model-free total variance. Smiles of very
different vol levels then occupy the same z-range, so the network spends its
capacity on shape, not on level.
"""

from __future__ import annotations

import numpy as np

STEPS_PER_YEAR = 1460                         # 4 steps/day: the validated default
TAU_DAYS = np.array([7, 14, 21, 30, 45, 60, 91, 121, 152, 182])
TAUS = TAU_DAYS / 365.0
Z = np.array([-7, -6, -5, -4, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3.0])
XI_KNOTS_DAYS = TAU_DAYS.copy()               # xi_0 piecewise constant on (prev, knot]
XI_KNOTS = XI_KNOTS_DAYS / 365.0
N_THETA = 6
N_XI = len(XI_KNOTS)


def total_var(xi_vals: np.ndarray, taus: np.ndarray = TAUS) -> np.ndarray:
    """int_0^tau xi_0 for piecewise-constant xi on XI_KNOTS. xi_vals (B, nk) -> (B, nT)."""
    edges = np.concatenate([[0.0], XI_KNOTS])
    cum = np.concatenate([np.zeros((xi_vals.shape[0], 1)), np.cumsum(xi_vals * np.diff(edges), axis=1)], axis=1)
    i = np.minimum(np.searchsorted(XI_KNOTS, taus, side="left"), len(XI_KNOTS) - 1)
    return cum[:, i] + xi_vals[:, i] * (taus - edges[i])


def log_strike_grid(xi_vals: np.ndarray) -> np.ndarray:
    """k = z sqrt(w_atm(tau)) per sample: (B, nT, nZ)."""
    w = total_var(xi_vals)
    return Z[None, None, :] * np.sqrt(w)[:, :, None]


def project_xi(fv) -> np.ndarray:
    """Project a ForwardVariance onto the surrogate knots, preserving total variance
    at every knot (average xi over each knot interval). Returns (nk,)."""
    edges = np.concatenate([[0.0], XI_KNOTS])
    return fv.integral(edges[:-1], edges[1:]) / np.diff(edges)


def to_forward_variance(xi_vals: np.ndarray):
    """Surrogate xi vector -> ForwardVariance (for the VIX quadrature)."""
    from ..models.forward_variance import ForwardVariance

    return ForwardVariance(XI_KNOTS.copy(), np.asarray(xi_vals, float).copy())
