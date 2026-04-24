"""Data access layer for the mean-variance frontier dashboard.

Responsibilities in this module:

- load ticker metadata from the local S&P 500 constituent file
- fetch and cache adjusted close prices from Yahoo Finance
- fetch and cache the 3-month Treasury rate from FRED
- retrieve latest market caps for size filtering
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf
from pandas.tseries.offsets import BDay

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICES_CACHE = DATA_DIR / "prices.parquet"
TICKERS_FILE = DATA_DIR / "sp500_tickers.csv"
FRED_CACHE = DATA_DIR / "dgs3mo.parquet"

# Horizon window sizes in trading days (approx 252/year, 21/month)
HORIZON_DAYS = {
    "1m": 21,
    "3m": 63,
    "6m": 126,
    "1y": 252,
    "5y": 1260,
}


def _ensure_data_dir() -> Path:
    """Create data directory if it doesn't exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def load_tickers() -> pd.DataFrame:
    """Load S&P 500 tickers with GICS sector/industry metadata from local file."""
    path = TICKERS_FILE
    if not path.exists():
        raise FileNotFoundError(f"Ticker file not found: {path}")
    df = pd.read_csv(path)
    # Normalize column names for consistency
    df.columns = [c.strip() for c in df.columns]
    required = {"Symbol", "Security", "GICS Sector", "GICS Sub-Industry"}
    missing = required.difference(df.columns)
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"Ticker file is missing required columns: {missing_str}")
    # Handle missing GICS - fill with 'Unknown'
    for col in ["GICS Sector", "GICS Sub-Industry"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str)
    return df


def fetch_prices(tickers: list[str], start: str = "2000-01-01") -> pd.DataFrame:
    """Fetch adjusted close prices from yfinance. Caches to parquet."""
    _ensure_data_dir()
    tickers = sorted(set(t for t in tickers if isinstance(t, str) and t.strip()))
    if not tickers:
        return pd.DataFrame()

    # Check cache: load existing and merge with fresh data if needed
    existing = pd.DataFrame()
    if PRICES_CACHE.exists():
        try:
            existing = pd.read_parquet(PRICES_CACHE)
        except Exception:
            pass

    # Determine which tickers need refresh
    missing = [t for t in tickers if t not in existing.columns] if not existing.empty else tickers
    cache_stale = False
    fetch_start = start
    if not existing.empty and len(existing.index) > 0:
        existing.index = pd.DatetimeIndex(existing.index).tz_localize(None)
        latest_cached = existing.index.max().normalize()
        latest_expected = BDay().rollback(pd.Timestamp.today().normalize())
        cache_stale = latest_cached < latest_expected
        if not missing and pd.Timestamp(start) >= existing.index.min() and cache_stale:
            fetch_start = max(pd.Timestamp(start), latest_cached - pd.Timedelta(days=7)).strftime("%Y-%m-%d")

    needs_refresh = (
        existing.empty
        or (pd.Timestamp(start) < existing.index.min() if len(existing) else True)
        or missing
        or cache_stale
    )

    if not needs_refresh and not missing:
        # Return cached slice
        mask = existing.columns.isin(tickers)
        return existing.loc[existing.index >= start, existing.columns[mask]].copy()

    # Fetch from yfinance (batch download)
    new_data = yf.download(
        tickers,
        start=fetch_start,
        end=None,
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
        actions=False,
        ignore_tz=True,
    )

    if new_data.empty:
        return existing.loc[existing.index >= start] if not existing.empty else pd.DataFrame()

    # Parse yfinance output: single ticker -> flat columns; multiple -> MultiIndex (ticker, field)
    prices = pd.DataFrame()
    if isinstance(new_data.columns, pd.MultiIndex):
        # group_by='ticker': columns are (TICKER, 'Close') etc.
        for t in tickers:
            if (t, "Close") in new_data.columns:
                prices[t] = new_data[(t, "Close")]
            elif t in new_data.columns.get_level_values(0):
                sub = new_data[t]
                prices[t] = sub["Close"] if "Close" in sub.columns else sub.iloc[:, 0]
    else:
        # Single ticker: columns are Open, High, Low, Close
        if "Close" in new_data.columns:
            prices[tickers[0]] = new_data["Close"]
        else:
            prices[tickers[0]] = new_data.iloc[:, 0]

    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
    prices = prices.dropna(how="all")

    # Merge with existing cache (accumulate all fetched tickers)
    if not existing.empty:
        combined = existing.combine_first(prices)
    else:
        combined = prices

    if not combined.empty:
        combined.to_parquet(PRICES_CACHE)

    cols = [c for c in tickers if c in combined.columns]
    return combined.loc[combined.index >= start, cols].copy() if cols else pd.DataFrame()


def get_risk_free_rate(as_of_date: pd.Timestamp) -> float:
    """Get FRED DGS3MO (3-month Treasury) as decimal. Uses latest available rate <= as_of_date."""
    _ensure_data_dir()
    as_of = pd.Timestamp(as_of_date).normalize()

    # Try cache first
    if FRED_CACHE.exists():
        try:
            cached = pd.read_parquet(FRED_CACHE)
            cached.index = pd.DatetimeIndex(cached.index)
            valid = cached[cached.index <= as_of].dropna()
            if not valid.empty:
                rate = float(valid.iloc[-1].iloc[0])
                return rate / 100.0  # FRED stores as pct
        except Exception:
            pass

    # Fetch from FRED
    try:
        from pandas_datareader import data as pdr

        start = "2000-01-01"
        end = (as_of + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        series = pdr.DataReader("DGS3MO", "fred", start=start, end=end)
        if series.empty:
            return 0.0
        series = series.dropna()
        series.index = pd.DatetimeIndex(series.index)
        valid = series[series.index <= as_of]
        if valid.empty:
            return 0.0
        rate = float(valid.iloc[-1].iloc[0])
        # Cache
        series.to_parquet(FRED_CACHE)
        return rate / 100.0
    except Exception:
        return 0.0


def get_market_caps(tickers: list[str], as_of_date: pd.Timestamp) -> pd.Series:
    """Fetch latest available market caps from yfinance for the requested tickers."""
    del as_of_date  # yfinance does not expose historical market cap snapshots.

    out = {ticker: 0.0 for ticker in tickers}
    if not tickers:
        return pd.Series(dtype=float)

    try:
        batch = yf.Tickers(" ".join(tickers))
        for ticker in tickers:
            try:
                stock = batch.tickers[ticker]
                market_cap = getattr(stock.fast_info, "get", lambda *_: None)("market_cap")
                if market_cap is None:
                    market_cap = stock.info.get("marketCap")
                out[ticker] = float(market_cap) if market_cap is not None and not pd.isna(market_cap) else 0.0
            except Exception:
                out[ticker] = 0.0
    except Exception:
        for ticker in tickers:
            try:
                stock = yf.Ticker(ticker)
                market_cap = getattr(stock.fast_info, "get", lambda *_: None)("market_cap")
                if market_cap is None:
                    market_cap = stock.info.get("marketCap")
                out[ticker] = float(market_cap) if market_cap is not None and not pd.isna(market_cap) else 0.0
            except Exception:
                out[ticker] = 0.0

    return pd.Series(out, dtype=float)


def size_bucket(market_cap: float) -> str:
    """Classify market cap into Small (<2B), Mid (2–10B), Large (>10B)."""
    if pd.isna(market_cap) or market_cap <= 0:
        return "Unknown"
    b = 1e9
    if market_cap < 2 * b:
        return "Small"
    if market_cap < 10 * b:
        return "Mid"
    return "Large"
