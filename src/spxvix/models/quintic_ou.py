r"""Quintic Ornstein-Uhlenbeck volatility model (Abi Jaber, Illand & Li, 2022).

    dS_t / S_t = sigma_t (rho dW_t + sqrt(1 - rho^2) dW^perp_t)
    sigma_t    = g_0(t) p(X_t),       p(x) = a0 + a1 x + a3 x^3 + a5 x^5
    X_t        = eps^(H - 1/2) int_0^t exp(-(1/2 - H)/eps (t - s)) dW_s
    g_0(t)^2   = xi_0(t) / E[p(X_t)^2]          =>  E[sigma_t^2] = xi_0(t)

X is an OU process: dX = -kappa X dt + nu dW, kappa = (1/2 - H)/eps, nu = eps^(H - 1/2),
X_0 = 0. A small eps (fast mean reversion) with large nu mimics rough-vol skew
explosion at short maturities; the odd quintic p gives the VIX smile its upward slope.
Because g_0 normalises p, only the *ratios* of the alphas matter.

SPX pricing (PyTorch): exact OU stepping with the exactly correlated Brownian
increment, and *conditional Monte Carlo*: given the W-path, log S_T is Gaussian, so
the W^perp integral is done in closed form (Romano-Touzi mixing):

    S_T | W  ~  S_eff * exp(sqrt(V_perp) Z - V_perp / 2)
    S_eff    =  exp(rho int sigma dW - rho^2/2 int sigma^2 dt),  V_perp = (1 - rho^2) int sigma^2 dt

and E[(S_T - K)^+] = E[ BlackCall(S_eff, K, V_perp) ]. This removes most of the
variance, makes prices smooth in K and in the parameters (good for autodiff
Greeks and Sobolev training), and the discrete S_eff is an exact martingale.

VIX pricing (NumPy, no simulation): X_t | X_T is Gaussian, so VIX_T^2 is a
degree-10 polynomial in X_T; futures and options are 1-D integrals against the
Gaussian law of X_T.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np
import torch

from .forward_variance import ForwardVariance

VIX_WINDOW = 30.0 / 365.0
_POWERS = (0, 1, 3, 5)
_BINOM = np.array([[comb(n, j) for j in range(11)] for n in range(11)], dtype=float)


@lru_cache(maxsize=8)
def _leggauss(n: int):
    return np.polynomial.legendre.leggauss(n)


# --------------------------------------------------------------------------- params
@dataclass(frozen=True)
class QuinticParams:
    rho: float
    H: float
    eps: float
    alpha: tuple[float, float, float, float]  # (a0, a1, a3, a5)

    @property
    def kappa(self) -> float:
        return (0.5 - self.H) / self.eps

    @property
    def nu(self) -> float:
        return self.eps ** (self.H - 0.5)

    def x_var(self, t):
        """Var(X_t) given X_0 = 0 (also the conditional variance over a horizon t)."""
        k = self.kappa
        return self.nu**2 * (-np.expm1(-2.0 * k * np.asarray(t, float))) / (2.0 * k)


# ------------------------------------------------------------ polynomial algebra
def p_coeffs(alpha) -> np.ndarray:
    c = np.zeros(6)
    for a, pw in zip(alpha, _POWERS):
        c[pw] = a
    return c


def p2_coeffs(alpha) -> np.ndarray:
    """Coefficients of p(x)^2, degree 10."""
    return np.convolve(p_coeffs(alpha), p_coeffs(alpha))


def std_normal_moments(n: int) -> np.ndarray:
    """E[Z^j], j = 0..n."""
    m = np.zeros(n + 1)
    m[0] = 1.0
    for j in range(2, n + 1, 2):
        m[j] = m[j - 2] * (j - 1)
    return m


def mean_p2(alpha, var) -> np.ndarray:
    """E[p(X)^2] for X ~ N(0, var), vectorised in var."""
    c = p2_coeffs(alpha)
    mu = std_normal_moments(10)
    var = np.asarray(var, float)
    return sum(c[j] * mu[j] * var ** (j / 2) for j in range(0, 11, 2))


# -------------------------------------------------------------------- SPX (torch)
@dataclass
class SpxMCResult:
    maturities: np.ndarray       # (nT,)
    log_strikes: np.ndarray      # (nK,)  k = ln(K/F)
    price: np.ndarray            # (nT, nK) undiscounted OTM price per unit forward
    stderr: np.ndarray           # (nT, nK) Monte Carlo standard error of price
    iv: np.ndarray               # (nT, nK) Black implied vol
    iv_stderr: np.ndarray        # (nT, nK) stderr / vega
    forward_err: np.ndarray      # (nT,) sample E[S_T] - 1 before moment matching


def _time_grid(maturities: np.ndarray, steps_per_year: int) -> np.ndarray:
    T = float(np.max(maturities))
    n = max(int(np.ceil(T * steps_per_year)), 1)
    grid = np.union1d(np.linspace(0.0, T, n + 1), maturities)
    return grid[np.concatenate([[True], np.diff(grid) > 1e-12])]


def simulate_paths(params: QuinticParams, xi0: ForwardVariance, maturities, n_paths: int = 50_000,
                   steps_per_year: int = 1460, seed: int = 0, antithetic: bool = True,
                   scheme: str = "trapezoid", device: str = "cpu", dtype=torch.float64):
    """Simulate (int sigma dW, int sigma^2 dt) up to each maturity, plus X_T.

    X is stepped exactly. The integrals use either
      * "euler":     left-point sums (exact discrete martingale, O(dt) bias), or
      * "trapezoid": trapezoid for int sigma^2 dt and Stratonovich midpoint for
                     int sigma dW minus the Ito correction 1/2 int g p'(X) nu dt
                     (sigma is a quintic in a fast OU, so left points are poor).
    Returns dict of torch tensors with shape (nT, n_paths): A, V, X.
    """
    if scheme not in ("euler", "trapezoid"):
        raise ValueError(scheme)
    mats = np.sort(np.asarray(maturities, float))
    grid = _time_grid(mats, steps_per_year)
    dt = np.diff(grid)
    k, nu = params.kappa, params.nu
    # Per-step exact OU moments and covariance with the Brownian increment.
    decay = np.exp(-k * dt)
    var_I = params.x_var(dt)
    cov_IW = nu * (-np.expm1(-k * dt)) / k
    beta = cov_IW / dt
    resid = np.sqrt(np.maximum(var_I - beta**2 * dt, 0.0))
    # g_0 on each step's left point, and its right-limit at the step's right end
    # (xi_0 is piecewise constant, so use the step's own xi value on both ends).
    # Endpoint g_0 for sigma keeps E[sigma_t^2] = xi_0 exact at every node; the Ito
    # correction uses midpoint g_0, because g_0(t) ~ 1/sqrt(t) near 0 when a0 -> 0
    # (Var X_0 = 0) and g_0(0) p'(X_0) = sqrt(xi)/a0 would inject a huge spurious drift.
    mid = 0.5 * (grid[:-1] + grid[1:])
    xi_step = xi0(mid)
    g = np.sqrt(xi_step / mean_p2(params.alpha, params.x_var(grid[:-1])))
    g_r = np.sqrt(xi_step / mean_p2(params.alpha, params.x_var(grid[1:])))
    g_m = np.sqrt(xi_step / mean_p2(params.alpha, params.x_var(mid)))

    gen = torch.Generator(device="cpu").manual_seed(seed)
    half = n_paths // 2 if antithetic else n_paths
    tt = lambda a: torch.as_tensor(a, dtype=dtype, device=device)  # noqa: E731
    a0, a1, a3, a5 = (float(a) for a in params.alpha)

    X = torch.zeros(n_paths, dtype=dtype, device=device)
    A = torch.zeros_like(X)
    V = torch.zeros_like(X)
    out_A, out_V, out_X = [], [], []
    mat_idx = set(np.searchsorted(grid, mats).tolist())
    for j in range(len(dt)):
        z = torch.randn(2, half, generator=gen, dtype=torch.float64).to(device=device, dtype=dtype)
        if antithetic:
            z = torch.cat([z, -z], dim=1)
        dW = float(np.sqrt(dt[j])) * z[0]
        h = float(dt[j])
        x2 = X * X
        p = a0 + X * (a1 + x2 * (a3 + a5 * x2))
        Xn = float(decay[j]) * X + float(beta[j]) * dW + float(resid[j]) * z[1]
        if scheme == "euler":
            sig = float(g[j]) * p
            A = A + sig * dW
            V = V + sig * sig * h
        else:
            xn2 = Xn * Xn
            pn = a0 + Xn * (a1 + xn2 * (a3 + a5 * xn2))
            dp = a1 + x2 * (3 * a3 + 5 * a5 * x2)
            dpn = a1 + xn2 * (3 * a3 + 5 * a5 * xn2)
            s0, s1 = float(g[j]) * p, float(g_r[j]) * pn
            ito = 0.25 * nu * h * float(g_m[j]) * (dp + dpn)
            A = A + 0.5 * (s0 + s1) * dW - ito
            V = V + 0.5 * (s0 * s0 + s1 * s1) * h
        X = Xn
        if j + 1 in mat_idx:
            out_A.append(A)
            out_V.append(V)
            out_X.append(X)
    return {"A": torch.stack(out_A), "V": torch.stack(out_V), "X": torch.stack(out_X),
            "maturities": mats}


def _black_undisc_torch(S, K, v, is_call: torch.Tensor):
    sv = torch.sqrt(torch.clamp(v, min=1e-300))
    d1 = (torch.log(S / K) + 0.5 * v) / sv
    d2 = d1 - sv
    ndtr = torch.special.ndtr
    call = S * ndtr(d1) - K * ndtr(d2)
    put = K * ndtr(-d2) - S * ndtr(-d1)
    return torch.where(is_call, call, put)


def price_spx(params: QuinticParams, xi0: ForwardVariance, maturities, log_strikes,
              n_paths: int = 50_000, steps_per_year: int = 1460, seed: int = 0,
              moment_match: bool = True, scheme: str = "trapezoid", device: str = "cpu",
              dtype=torch.float64) -> SpxMCResult:
    """OTM SPX option prices and implied vols on a (maturity x log-strike) grid, F = 1."""
    from ..data.black import black_price, greeks, implied_vol

    sim = simulate_paths(params, xi0, maturities, n_paths, steps_per_year, seed,
                         scheme=scheme, device=device, dtype=dtype)
    mats = sim["maturities"]
    kk = np.asarray(log_strikes, float)
    rho = params.rho
    S_eff = torch.exp(rho * sim["A"] - 0.5 * rho**2 * sim["V"])           # (nT, N)
    fwd_err = (S_eff.mean(dim=1) - 1.0).cpu().numpy()
    if moment_match:  # enforce E[S_T] = F exactly: the forward is an input, not an output
        S_eff = S_eff / S_eff.mean(dim=1, keepdim=True)
    Vp = (1.0 - rho**2) * sim["V"]
    K = torch.as_tensor(np.exp(kk), dtype=dtype, device=device)
    is_call = K >= 1.0
    price = np.empty((len(mats), len(kk)))
    se = np.empty_like(price)
    for i in range(len(mats)):  # one maturity at a time keeps memory at N x nK
        pay = _black_undisc_torch(S_eff[i, :, None], K[None, :], Vp[i, :, None], is_call)
        price[i] = pay.mean(dim=0).cpu().numpy()
        se[i] = (pay.std(dim=0) / np.sqrt(pay.shape[0])).cpu().numpy()

    T = mats[:, None] * np.ones_like(kk)[None, :]
    Kn = np.exp(kk)[None, :] * np.ones_like(T)
    callm = Kn >= 1.0
    iv = implied_vol(price, 1.0, Kn, T, callm)
    _, vega = greeks(1.0, Kn, T, iv, callm)
    with np.errstate(divide="ignore", invalid="ignore"):
        iv_se = se / vega
    return SpxMCResult(mats, kk, price, se, iv, iv_se, fwd_err)


# ------------------------------------------------------------------- VIX (numpy)
def vix2_poly(params: QuinticParams, xi0: ForwardVariance, T: float, window: float = VIX_WINDOW,
              n_gl: int = 40) -> np.ndarray:
    """Coefficients b_j (j = 0..10) with VIX_T^2 = sum_j b_j X_T^j (annualised variance).

    VIX_T^2 = (1/window) int_T^{T+window} g_0(t)^2 E_T[p(X_t)^2] dt,
    X_t | X_T ~ N(X_T e^{-kappa u}, v(u)), u = t - T.
    """
    c = p2_coeffs(params.alpha)
    mu = std_normal_moments(10)
    # Composite Gauss-Legendre split at the knots of xi_0: the integrand is smooth
    # on each piece, so the quadrature is exact to machine precision.
    edges = np.unique(np.concatenate([[T, T + window], xi0.t[(xi0.t > T) & (xi0.t < T + window)]]))
    z, w0 = _leggauss(n_gl)
    t = np.concatenate([a + 0.5 * (b_ - a) * (z + 1.0) for a, b_ in zip(edges[:-1], edges[1:])])
    w = np.concatenate([0.5 * (b_ - a) * w0 for a, b_ in zip(edges[:-1], edges[1:])])
    u = t - T
    g2 = xi0(t) / mean_p2(params.alpha, params.x_var(t))
    e = np.exp(-params.kappa * u)
    s = np.sqrt(params.x_var(u))
    # b_j = sum_n c_n C(n,j) mu_{n-j} int w g2 e^j s^(n-j), vectorised over (n, j, nodes).
    pw = np.arange(11)
    Ej = e[None, :] ** pw[:, None]                        # (11, nodes): e^j
    Sm = s[None, :] ** pw[:, None]                        # (11, nodes): s^m
    I = (Ej * w * g2) @ Sm.T                              # I[j, m] = int w g2 e^j s^m
    b = np.zeros(11)
    for j in range(11):
        n = np.arange(j, 11)
        b[j] = np.sum(c[n] * _BINOM[n, j] * mu[n - j] * I[j, n - j])
    return b / window


@dataclass
class VixResult:
    T: float
    future: float
    strikes: np.ndarray
    price: np.ndarray   # undiscounted OTM prices (puts below the future, calls above)
    iv: np.ndarray      # Black implied vol on the VIX future


def price_vix(params: QuinticParams, xi0: ForwardVariance, T: float, strikes,
              n_grid: int = 4001, zmax: float = 10.0) -> VixResult:
    """VIX future and OTM VIX options (VIX in index points, e.g. 18.5) at expiry T."""
    from ..data.black import implied_vol

    b = vix2_poly(params, xi0, T)
    sd = np.sqrt(params.x_var(T))
    zg = np.linspace(-zmax, zmax, n_grid)
    dens = np.exp(-0.5 * zg**2) / np.sqrt(2 * np.pi)
    wts = np.full(n_grid, zg[1] - zg[0])
    wts[0] = wts[-1] = 0.5 * wts[0]
    vix = 100.0 * np.sqrt(np.maximum(np.polynomial.polynomial.polyval(sd * zg, b), 0.0))
    q = wts * dens
    fut = float(np.sum(q * vix))
    K = np.asarray(strikes, float)
    is_call = K >= fut
    pay = np.where(is_call[:, None], np.maximum(vix[None, :] - K[:, None], 0.0),
                   np.maximum(K[:, None] - vix[None, :], 0.0))
    price = pay @ q
    iv = implied_vol(price, fut, K, T, is_call)
    return VixResult(T, fut, K, price, iv)
