"""Streamlit UI components for the mean-variance frontier dashboard."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def frontier_chart(
    frontier_vols: list[float],
    frontier_rets: list[float],
    asset_vols: np.ndarray,
    asset_rets: np.ndarray,
    tickers: list[str],
    min_var_vol: float,
    min_var_ret: float,
    tangency_vol: Optional[float],
    tangency_ret: Optional[float],
    rf: float,
    selected_idx: int,
    ticker_to_name: Optional[dict[str, str]] = None,
) -> go.Figure:
    """Build main efficient frontier Plotly chart."""
    ticker_to_name = ticker_to_name or {}

    fig = go.Figure()

    # Efficient frontier line (sort by vol so line connects left-to-right)
    if frontier_vols and frontier_rets:
        pts = sorted(zip(frontier_vols, frontier_rets), key=lambda p: p[0])
        f_vols = [v * 100 for v, _ in pts]
        f_rets = [r * 100 for _, r in pts]
        fig.add_trace(
            go.Scatter(
                x=f_vols,
                y=f_rets,
                mode="lines+markers",
                name="Efficient Frontier",
                line=dict(color="#2563eb", width=3),
                marker=dict(size=6),
                hoverinfo="text",
                text=[
                    f"Vol: {v:.2f}%<br>Ret: {r:.2f}%"
                    for v, r in zip(f_vols, f_rets)
                ],
            )
        )

    # Individual assets
    fig.add_trace(
        go.Scatter(
            x=asset_vols * 100,
            y=asset_rets * 100,
            mode="markers+text",
            name="Assets",
            marker=dict(size=8, color="#64748b", symbol="circle-open"),
            text=[ticker_to_name.get(t, t) or t for t in tickers],
            textposition="top center",
            textfont=dict(size=9),
            hoverinfo="text",
            hovertext=[
                f"{ticker_to_name.get(t, t) or t}<br>Vol: {v*100:.2f}%<br>Ret: {r*100:.2f}%"
                for t, v, r in zip(tickers, asset_vols, asset_rets)
            ],
        )
    )

    # Min variance portfolio
    fig.add_trace(
        go.Scatter(
            x=[min_var_vol * 100],
            y=[min_var_ret * 100],
            mode="markers",
            name="Min Variance",
            marker=dict(size=14, color="#059669", symbol="diamond"),
            hoverinfo="text",
            hovertext=f"Min Variance<br>Vol: {min_var_vol*100:.2f}%<br>Ret: {min_var_ret*100:.2f}%",
        )
    )

    # Tangency portfolio
    if tangency_vol is not None and tangency_ret is not None:
        fig.add_trace(
            go.Scatter(
                x=[tangency_vol * 100],
                y=[tangency_ret * 100],
                mode="markers",
                name="Tangency (Max Sharpe)",
                marker=dict(size=14, color="#dc2626", symbol="star"),
                hoverinfo="text",
                hovertext=f"Tangency<br>Vol: {tangency_vol*100:.2f}%<br>Ret: {tangency_ret*100:.2f}%",
            )
        )

    # Selected frontier point
    if 0 <= selected_idx < len(frontier_vols):
        fig.add_trace(
            go.Scatter(
                x=[frontier_vols[selected_idx] * 100],
                y=[frontier_rets[selected_idx] * 100],
                mode="markers",
                name="Selected",
                marker=dict(size=12, color="#7c3aed", symbol="square"),
            )
        )

    fig.update_layout(
        title="Mean-Variance Efficient Frontier",
        xaxis_title="Volatility (Ann. %)",
        yaxis_title="Expected Return (Ann. %)",
        hovermode="closest",
        template="plotly_white",
        height=550,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def weights_bar_chart(weights: np.ndarray, tickers: list[str], title: str = "Portfolio Weights") -> go.Figure:
    """Bar chart of portfolio weights."""
    df = pd.DataFrame({"Ticker": tickers, "Weight": weights * 100})
    df = df.sort_values("Weight", ascending=True)
    colors = ["#059669" if w >= 0 else "#dc2626" for w in df["Weight"]]
    fig = go.Figure(
        go.Bar(
            x=df["Weight"],
            y=df["Ticker"],
            orientation="h",
            marker_color=colors,
            text=[f"{w:.2f}%" for w in df["Weight"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Weight (%)",
        yaxis_title="",
        template="plotly_white",
        height=max(400, len(tickers) * 18),
        margin=dict(l=80),
        showlegend=False,
    )
    return fig


def correlation_heatmap(
    corr: pd.DataFrame,
    max_assets: int = 50,
    ranking_scores: Optional[pd.Series] = None,
) -> go.Figure:
    """Correlation heatmap, limited to max_assets for readability."""
    n_orig = len(corr)
    if n_orig > max_assets:
        if ranking_scores is not None:
            ranked = (
                ranking_scores.reindex(corr.index)
                .fillna(-np.inf)
                .sort_values(ascending=False)
                .head(max_assets)
                .index
            )
            corr = corr.loc[ranked, ranked]
        else:
            corr = corr.iloc[:max_assets, :max_assets]
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="RdBu",
            zmid=0,
            zmin=-1,
            zmax=1,
        )
    )
    fig.update_layout(
        title=f"Return Correlation ({len(corr)} of {n_orig} assets)" if n_orig > max_assets else "Return Correlation",
        template="plotly_white",
        height=max(450, len(corr) * 12),
        xaxis=dict(tickangle=-45),
    )
    return fig


def summary_cards(
    n_assets: int,
    window_start: str,
    window_end: str,
    rf_pct: float,
    cov_estimator: str,
    mean_estimator: str,
    long_only: bool,
    max_weight: float,
) -> None:
    """Render summary metric cards (for Streamlit columns)."""
    import streamlit as st

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Assets", n_assets)
    with c2:
        st.metric("Window", f"{window_start[:10]} → {window_end[:10]}")
    with c3:
        st.metric("Rf (3mo)", f"{rf_pct:.2f}%")
    with c4:
        est = f"{cov_estimator} / {mean_estimator}"
        st.metric("Estimators", est)

    st.caption(
        f"Constraints: {'Long-only' if long_only else 'Shorting allowed'}, "
        f"max weight per asset: {max_weight*100:.0f}%"
    )
