"""Constrained portfolio optimization routines built on top of cvxpy.

The functions in this module operate on annualized expected returns and a
daily covariance matrix, returning portfolio weights plus derived return and
volatility statistics.
"""

from __future__ import annotations

from typing import Optional

import cvxpy as cp
import numpy as np


def minimize_variance(
    sigma: np.ndarray,
    mu: np.ndarray,
    target_return: Optional[float] = None,
    long_only: bool = True,
    max_weight: float = 1.0,
    allow_shorting: bool = False,
    leverage_cap: float = 1.5,
) -> tuple[Optional[np.ndarray], float, float]:
    """
    Min variance portfolio subject to optional return constraint.
    Returns (weights, portfolio_return, portfolio_vol) or (None, nan, nan) if infeasible.
    """
    n = sigma.shape[0]
    w = cp.Variable(n)

    objective = cp.Minimize(cp.quad_form(w, sigma))
    constraints = [cp.sum(w) == 1]

    if long_only and not allow_shorting:
        constraints.append(w >= 0)
        constraints.append(w <= max_weight)
    else:
        constraints.append(cp.sum(cp.abs(w)) <= leverage_cap)
        constraints.append(w <= max_weight)
        constraints.append(w >= -max_weight)

    if target_return is not None:
        constraints.append(mu @ w >= target_return)

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(verbose=False)
        if prob.status not in ("optimal", "optimal_inaccurate"):
            return None, np.nan, np.nan
        w_val = np.array(w.value).flatten()
        ret = float(mu @ w_val)
        vol = float(np.sqrt(w_val @ sigma @ w_val))
        return w_val, ret, vol
    except Exception:
        return None, np.nan, np.nan


def max_sharpe(
    sigma: np.ndarray,
    mu: np.ndarray,
    rf: float,
    long_only: bool = True,
    max_weight: float = 1.0,
    allow_shorting: bool = False,
    leverage_cap: float = 1.5,
) -> tuple[Optional[np.ndarray], float, float, float]:
    """
    Maximize Sharpe ratio (tangency portfolio).
    Returns (weights, ret, vol, sharpe) or (None, nan, nan, nan) if infeasible.
    """
    n = sigma.shape[0]
    mu_excess = mu - rf

    # Use variable k for 1/sum(y) trick: max (mu' y) / sqrt(y' Sigma y) s.t. y in cone
    y = cp.Variable(n)
    k = cp.Variable()

    constraints = [
        cp.sum(y) == k,
        k >= 1e-6,
    ]
    if long_only and not allow_shorting:
        constraints.append(y >= 0)
    else:
        constraints.append(cp.sum(cp.abs(y)) <= leverage_cap * k)
    constraints.append(y <= max_weight * k)
    if not allow_shorting:
        constraints.append(y >= 0)

    # Max (mu - rf)' y s.t. y' Sigma y <= 1 (and other constraints)
    # Reparameterize: let y = k * w, then we want to max (mu' y) with y' Sigma y = 1
    # Standard trick: max t s.t. (mu-rf)' y >= t, sqrt(y' Sigma y) <= 1
    # Or: max (mu-rf)' y / sqrt(y' Sigma y).
    # Equivalent QP: min y' Sigma y s.t. (mu-rf)' y = 1, y in constraints.
    # See http://stanford.edu/class/ee364a/lectures/portfolio.pdf

    constraints_t = [
        cp.sum(y) == k,
        mu_excess @ y == 1,
        k >= 1e-6,
    ]
    if long_only and not allow_shorting:
        constraints_t.append(y >= 0)
        constraints_t.append(y <= max_weight * k)
    else:
        constraints_t.append(cp.sum(cp.abs(y)) <= leverage_cap * k)
        constraints_t.append(y <= max_weight * k)
        constraints_t.append(y >= -max_weight * k)

    objective = cp.Minimize(cp.quad_form(y, sigma))
    prob = cp.Problem(objective, constraints_t)
    try:
        prob.solve(verbose=False)
        if prob.status not in ("optimal", "optimal_inaccurate"):
            return None, np.nan, np.nan, np.nan
        y_val = np.array(y.value).flatten()
        k_val = float(k.value)
        w_val = y_val / k_val
        ret = float(mu @ w_val)
        vol = float(np.sqrt(w_val @ sigma @ w_val))
        sharpe = (ret - rf) / vol if vol > 1e-10 else 0.0
        return w_val, ret, vol, sharpe
    except Exception:
        return None, np.nan, np.nan, np.nan


def efficient_frontier(
    sigma: np.ndarray,
    mu: np.ndarray,
    n_points: int = 25,
    long_only: bool = True,
    max_weight: float = 1.0,
    allow_shorting: bool = False,
    leverage_cap: float = 1.5,
) -> tuple[list[np.ndarray], list[float], list[float]]:
    """
    Compute efficient frontier by solving for a grid of target returns.
    Returns (list of weight arrays, list of returns, list of vols).
    """
    # Min var (no return constraint)
    w_min, r_min, v_min = minimize_variance(
        sigma, mu, target_return=None,
        long_only=long_only, max_weight=max_weight,
        allow_shorting=allow_shorting, leverage_cap=leverage_cap,
    )
    if w_min is None:
        return [], [], []

    # Upper bound: max achievable return (long-only: max(mu); with shorts: can be higher)
    r_high = float(np.max(mu))
    r_low = r_min

    targets = np.linspace(r_low, r_high, n_points)
    weights_list = []
    returns_list = []
    vols_list = []

    for t in targets:
        w, r, v = minimize_variance(
            sigma, mu, target_return=float(t),
            long_only=long_only, max_weight=max_weight,
            allow_shorting=allow_shorting, leverage_cap=leverage_cap,
        )
        if w is not None:
            weights_list.append(w)
            returns_list.append(r)
            vols_list.append(v)

    return weights_list, returns_list, vols_list


def individual_asset_stats(mu: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (returns, vols) for each asset."""
    vols = np.sqrt(np.diag(sigma))
    return mu.copy(), vols
