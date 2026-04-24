"""
Mean-Variance Efficient Frontier Dashboard.

This module wires together the full Streamlit application:

- load ticker metadata
- fetch and cache prices and risk-free data
- apply universe and data-quality filters
- estimate expected returns and covariance
- solve optimization problems for the frontier, minimum-variance portfolio,
  and tangency portfolio
- render interactive charts and summary panels
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from pandas.tseries.offsets import BDay

from src.data import (
    HORIZON_DAYS,
    fetch_prices,
    get_market_caps,
    get_risk_free_rate,
    load_tickers,
    size_bucket,
)
from src.optimizer import efficient_frontier, max_sharpe, minimize_variance
from src.returns import compute_mu_sigma, filter_by_coverage, log_returns
from src.ui import correlation_heatmap, frontier_chart, summary_cards, weights_bar_chart


@st.cache_data(ttl=3600)
def _load_tickers_cached() -> pd.DataFrame:
    """Cache ticker metadata to avoid repeated disk reads during Streamlit reruns."""
    return load_tickers()


@st.cache_data(ttl=3600)
def _fetch_prices_cached(tickers: tuple[str], start: str) -> pd.DataFrame:
    """Cache price retrieval across reruns for the same ticker set and start date."""
    return fetch_prices(list(tickers), start=start)


@st.cache_data(ttl=3600)
def _get_rf_cached(as_of: str) -> float:
    """Cache risk-free-rate lookup keyed by as-of date."""
    return get_risk_free_rate(pd.Timestamp(as_of))


@st.cache_data(ttl=3600)
def _get_market_caps_cached(tickers: tuple[str], as_of: str) -> pd.Series:
    """Cache market-cap lookup for the selected universe and as-of date."""
    return get_market_caps(list(tickers), pd.Timestamp(as_of))


# Daily to annual vol: multiply by sqrt(252)
ANNUALIZE_VOL = np.sqrt(252)


def _get_previous_trading_day(d: pd.Timestamp) -> pd.Timestamp:
    """Snap weekends/holidays back to the latest business day without shifting valid weekdays."""
    return BDay().rollback(pd.Timestamp(d).normalize())


def main() -> None:
    """Render the Streamlit dashboard and execute the end-to-end analytics flow."""
    st.set_page_config(page_title="Mean-Variance Frontier", page_icon="📈", layout="wide")
    st.title("Mean-Variance Efficient Frontier Dashboard")

    # ----- Load base universe -----
    try:
        meta = _load_tickers_cached()
    except FileNotFoundError as e:
        st.error(str(e))
        st.info("Place sp500_tickers.csv in the data/ directory.")
        return
    except ValueError as e:
        st.error(str(e))
        return

    tickers_all = meta["Symbol"].astype(str).tolist()
    sector_options = ["(All)"] + sorted(meta["GICS Sector"].dropna().unique().tolist())
    industry_options = ["(All)"] + sorted(meta["GICS Sub-Industry"].dropna().unique().tolist())

    # ----- Sidebar controls -----
    with st.sidebar:
        st.header("Filters")
        sectors = st.multiselect("GICS Sector", sector_options, default=["(All)"])
        industries = st.multiselect("GICS Sub-Industry", industry_options, default=["(All)"])

        size_filter = st.multiselect(
            "Market Cap Size",
            ["Small", "Mid", "Large"],
            default=["Small", "Mid", "Large"],
            help="Small <2B, Mid 2-10B, Large >10B",
        )

        st.header("Window")
        horizon = st.selectbox("Horizon", list(HORIZON_DAYS.keys()), index=3)  # 1y default
        as_of_raw = st.date_input("As-of Date", value=pd.Timestamp.today())
        as_of = _get_previous_trading_day(pd.Timestamp(as_of_raw))

        st.header("Constraints")
        constraint_mode = st.radio(
            "Portfolio type",
            ["long_only", "allow_shorting"],
            index=0,
            format_func=lambda x: "Long-only" if x == "long_only" else "Allow shorting",
        )
        allow_shorting = constraint_mode == "allow_shorting"
        long_only = not allow_shorting
        max_weight = st.slider("Max weight per asset (%)", 1, 50, 5) / 100.0
        leverage_cap = st.slider("Leverage cap", 1.0, 2.0, 1.5, 0.1, disabled=not allow_shorting)

        st.header("Estimators")
        cov_estimator = st.radio("Covariance", ["ledoit_wolf", "sample"], format_func=lambda x: "Ledoit-Wolf" if x == "ledoit_wolf" else "Sample")
        mean_estimator = st.radio("Mean", ["sample", "ewma"], format_func=lambda x: "Sample" if x == "sample" else "EWMA")
        ewma_span = st.number_input("EWMA span (days)", 5, 252, 63) if mean_estimator == "ewma" else 63

        st.header("Universe")
        universe_cap = st.number_input("Top-N by market cap", 10, 500, 500)
        coverage_threshold = st.slider("Min coverage (%)", 50, 100, 80) / 100.0

    # ----- Apply sector/industry filter -----
    filtered = meta.copy()
    if sectors and "(All)" not in sectors:
        filtered = filtered[filtered["GICS Sector"].isin(sectors)]
    if industries and "(All)" not in industries:
        filtered = filtered[filtered["GICS Sub-Industry"].isin(industries)]
    tickers_filtered = filtered["Symbol"].astype(str).tolist()

    if not tickers_filtered:
        st.warning("No tickers match the selected sector/industry filters.")
        return

    # ----- Fetch prices -----
    ndays = HORIZON_DAYS[horizon]
    window_end = as_of
    start_str = "2000-01-01"

    with st.spinner("Loading price data..."):
        prices = _fetch_prices_cached(tuple(tickers_filtered), start_str)

    if prices.empty:
        st.error("No price data available. Check your internet connection.")
        return

    # ----- Window and returns -----
    prices_window = prices.loc[prices.index <= window_end].tail(ndays + 50)
    if len(prices_window) < ndays * coverage_threshold:
        st.warning(f"Insufficient trading days in window. Got {len(prices_window)}, need ~{int(ndays * coverage_threshold)}.")
        return

    returns = log_returns(prices_window)
    ret_filtered, coverage = filter_by_coverage(returns, coverage_threshold)
    tickers_covered = ret_filtered.columns.tolist()

    if len(tickers_covered) < 5:
        st.error("Fewer than 5 assets pass the coverage threshold. Relax filters or threshold.")
        return

    # ----- Market cap filter -----
    with st.spinner("Fetching market caps..."):
        mcap_series = _get_market_caps_cached(tuple(tickers_covered), as_of)

    usable_market_caps = mcap_series[mcap_series > 0]
    if len(usable_market_caps) >= 5:
        size_map = mcap_series.apply(size_bucket)
        if size_filter:
            tickers_size = size_map[size_map.isin(size_filter)].index.tolist()
        else:
            tickers_size = tickers_covered

        # Sort by market cap descending, take top-N
        mcap_sorted = mcap_series.reindex(tickers_size).sort_values(ascending=False)
        tickers_final = mcap_sorted.head(universe_cap).index.tolist()
    else:
        st.warning(
            "Market cap data is unavailable, so size filters and Top-N selection were skipped."
        )
        tickers_final = tickers_covered[:universe_cap]

    if len(tickers_final) < 5:
        st.error("Fewer than 5 assets after size/universe filters. Relax constraints.")
        return

    ret_final = ret_filtered[tickers_final].dropna(how="all")

    # ----- Compute mu, sigma -----
    mu, sigma, tickers_opt = compute_mu_sigma(
        ret_final, cov_estimator, mean_estimator, ewma_span
    )
    if len(tickers_opt) < 5:
        st.error("Insufficient data for optimization.")
        return

    rf = _get_rf_cached(as_of.strftime("%Y-%m-%d"))

    # ----- Optimization -----
    with st.spinner("Computing efficient frontier..."):
        weights_list, rets_list, vols_list = efficient_frontier(
            sigma, mu,
            n_points=25,
            long_only=long_only and not allow_shorting,
            max_weight=max_weight,
            allow_shorting=allow_shorting,
            leverage_cap=leverage_cap,
        )

    w_min, r_min, v_min = minimize_variance(
        sigma, mu, target_return=None,
        long_only=long_only and not allow_shorting,
        max_weight=max_weight,
        allow_shorting=allow_shorting,
        leverage_cap=leverage_cap,
    )

    w_tan, r_tan, v_tan, _ = max_sharpe(
        sigma, mu, rf,
        long_only=long_only and not allow_shorting,
        max_weight=max_weight,
        allow_shorting=allow_shorting,
        leverage_cap=leverage_cap,
    )

    asset_rets = np.asarray(mu)
    asset_vols = np.sqrt(np.diag(np.asarray(sigma))) * ANNUALIZE_VOL

    # Annualize all volatilities (returns are already annualized; sigma is daily)
    vols_list = [v * ANNUALIZE_VOL for v in vols_list]
    v_min = v_min * ANNUALIZE_VOL if not np.isnan(v_min) else v_min
    v_tan = v_tan * ANNUALIZE_VOL if w_tan is not None and not np.isnan(v_tan) else v_tan

    ticker_names = dict(zip(meta["Symbol"].astype(str), meta["Security"].astype(str)))

    # ----- Summary cards -----
    summary_cards(
        n_assets=len(tickers_opt),
        window_start=str(prices_window.index.min()),
        window_end=str(prices_window.index.max()),
        rf_pct=rf * 100,
        cov_estimator="Ledoit-Wolf" if cov_estimator == "ledoit_wolf" else "Sample",
        mean_estimator="Sample" if mean_estimator == "sample" else "EWMA",
        long_only=long_only and not allow_shorting,
        max_weight=max_weight,
    )

    # ----- Frontier point selector -----
    selected_idx = 0
    if weights_list and rets_list and vols_list:
        selected_idx = st.slider(
            "Frontier point (for weights)",
            0,
            len(weights_list) - 1,
            0,
        )
        if 0 <= selected_idx < len(rets_list):
            st.caption(
                f"Point #{selected_idx + 1}: Ret = {rets_list[selected_idx] * 100:.1f}%, "
                f"Vol = {vols_list[selected_idx] * 100:.1f}%"
            )

    # ----- Main chart -----
    fig = frontier_chart(
        frontier_vols=vols_list,
        frontier_rets=rets_list,
        asset_vols=asset_vols,
        asset_rets=asset_rets,
        tickers=tickers_opt,
        min_var_vol=v_min,
        min_var_ret=r_min,
        tangency_vol=v_tan if w_tan is not None else None,
        tangency_ret=r_tan if w_tan is not None else None,
        rf=rf,
        selected_idx=selected_idx,
        ticker_to_name=ticker_names,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ----- Weights bar chart -----
    if weights_list and 0 <= selected_idx < len(weights_list):
        w_sel = weights_list[selected_idx]
        title = f"Portfolio Weights (Point #{selected_idx+1}: Ret={rets_list[selected_idx]*100:.2f}%, Vol={vols_list[selected_idx]*100:.2f}%)"
        fig_w = weights_bar_chart(w_sel, tickers_opt, title=title)
        st.plotly_chart(fig_w, use_container_width=True)

    # ----- Correlation heatmap -----
    corr = ret_final.corr()
    realized_vol = ret_final.std().mul(ANNUALIZE_VOL).sort_values(ascending=False)
    fig_corr = correlation_heatmap(corr, max_assets=50, ranking_scores=realized_vol)
    st.plotly_chart(fig_corr, use_container_width=True)

    st.caption("Assumptions: daily log returns, annualized (252 days). Risk-free rate: FRED DGS3MO.")


if __name__ == "__main__":
    main()
