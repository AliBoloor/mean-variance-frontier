"""Return engineering and statistical estimators used by the optimizer.

The dashboard works from daily log returns, then derives:

- expected return estimates
- covariance estimates
- coverage-based asset filtering
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns from adjusted close prices."""
    return np.log(prices / prices.shift(1)).dropna(how="all")


def coverage_fraction(returns: pd.DataFrame) -> pd.Series:
    """Fraction of non-NaN days per asset in the returns panel."""
    return returns.notna().mean()


def filter_by_coverage(
    returns: pd.DataFrame, threshold: float
) -> tuple[pd.DataFrame, pd.Series]:
    """Keep assets with coverage >= threshold. Returns (filtered returns, coverage series)."""
    cov = coverage_fraction(returns)
    keep = cov >= threshold
    return returns.loc[:, keep], cov


def sample_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Sample covariance matrix of returns (uses complete rows only for consistency)."""
    clean = returns.dropna()
    if clean.empty or len(clean) < 5:
        cov = returns.cov()
        # Replace any remaining NaN with var on diagonal, small value elsewhere
        cov = cov.fillna(0)
        np.fill_diagonal(cov.values, np.maximum(np.diag(cov.values), 1e-8))
        return cov
    return clean.cov()


def ledoit_wolf_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Ledoit-Wolf shrunk covariance matrix."""
    # Use only complete rows for estimation (drop rows with any NaN)
    clean = returns.dropna()
    if clean.empty or len(clean) < 10:
        return sample_covariance(returns)
    arr = clean.values
    lw = LedoitWolf()
    lw.fit(arr)
    return pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)


def sample_mean(returns: pd.DataFrame) -> pd.Series:
    """Sample mean of returns (annualized by default for daily data)."""
    daily = returns.mean()
    return daily * 252  # annualize


def ewma_mean(
    returns: pd.DataFrame, span: int = 63
) -> pd.Series:
    """EWMA mean of returns. Uses last observation. Annualized."""
    ewma = returns.ewm(span=span, adjust=False).mean()
    last = ewma.iloc[-1]
    return last * 252  # annualize


def compute_mu_sigma(
    returns: pd.DataFrame,
    cov_estimator: Literal["sample", "ledoit_wolf"],
    mean_estimator: Literal["sample", "ewma"],
    ewma_span: int = 63,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Compute expected returns (mu) and covariance (sigma) using chosen estimators.
    Returns (mu, sigma, tickers) as numpy arrays for use in optimizer.
    """
    tickers = list(returns.columns)
    if cov_estimator == "ledoit_wolf":
        cov_df = ledoit_wolf_covariance(returns)
    else:
        cov_df = sample_covariance(returns)

    if mean_estimator == "ewma":
        mu_series = ewma_mean(returns, span=ewma_span)
    else:
        mu_series = sample_mean(returns)

    # Align and convert to numpy
    mu = mu_series.reindex(tickers).fillna(0).values.astype(np.float64)
    sigma = cov_df.reindex(index=tickers, columns=tickers).fillna(0).values.astype(np.float64)

    # Ensure sigma has no NaN/Inf and is PSD (numerical safety)
    sigma = np.nan_to_num(sigma, nan=1e-6, posinf=1e6, neginf=-1e6)
    np.fill_diagonal(sigma, np.maximum(np.diag(sigma), 1e-8))
    eigvals = np.linalg.eigvalsh(sigma)
    if eigvals.min() < 1e-8:
        sigma = sigma + np.eye(len(tickers)) * (1e-8 - eigvals.min())

    return mu, sigma, tickers
