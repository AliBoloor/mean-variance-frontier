# Mean-Variance Efficient Frontier Dashboard

Interactive Streamlit application for exploring mean-variance portfolio construction on a filtered S&P 500 universe. The app pulls market data, estimates expected returns and covariance, solves constrained portfolio optimization problems, and visualizes the resulting efficient frontier.

## What This Project Does

Given a selected stock universe and estimation window, the app:

- loads S&P 500 ticker metadata with GICS sector and sub-industry labels
- downloads and caches adjusted close price history from Yahoo Finance
- computes daily log returns over the selected horizon
- filters assets by data coverage and market-cap size
- estimates annualized expected returns and a covariance matrix
- solves for:
  - the minimum-variance portfolio
  - a grid of efficient-frontier portfolios
  - the tangency portfolio (maximum Sharpe ratio relative to the risk-free rate)
- visualizes the results in an interactive dashboard

This makes it useful both as a portfolio analytics demo and as a compact reference implementation of classical mean-variance optimization in Python.

## Core Features

- `Streamlit` dashboard with a single-file entrypoint in `app.py`
- S&P 500 universe filtering by sector, sub-industry, and market-cap bucket
- Price and rate caching in local parquet files for faster reruns
- Expected return estimators:
  - sample mean
  - EWMA mean
- Covariance estimators:
  - sample covariance
  - Ledoit-Wolf shrinkage
- Portfolio constraints:
  - long-only with per-asset weight caps
  - optional shorting with an absolute leverage cap
- Visualization:
  - efficient frontier
  - asset risk/return scatter
  - minimum-variance and tangency portfolios
  - selected-portfolio weight chart
  - correlation heatmap

## Data Sources

- `Yahoo Finance` via `yfinance`
  - adjusted close price history
  - latest market capitalization values used for size filtering and top-N selection
- `FRED` via `pandas-datareader`
  - `DGS3MO`, the 3-month Treasury constant maturity rate, used as the risk-free rate
- Local metadata file:
  - `data/sp500_tickers.csv`

Important implementation detail: market capitalization is not historical. The app uses the latest value returned by Yahoo Finance, even when the selected as-of date is in the past.

## Modeling Assumptions

- returns are daily log returns
- expected returns are annualized by multiplying daily means by `252`
- volatility is annualized by multiplying daily standard deviation by `sqrt(252)`
- covariance is estimated from daily returns
- the optimization enforces full investment: portfolio weights sum to `1`
- in shorting mode, exposure is bounded by `sum(abs(weights)) <= leverage_cap`

These choices are standard for a teaching/demo tool, but they materially affect results. The app is best treated as an exploratory analytics interface, not production portfolio construction infrastructure.

## Quick Start

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Ensure ticker metadata exists

The app expects:

```text
data/sp500_tickers.csv
```

Required columns:

- `Symbol`
- `Security`
- `GICS Sector`
- `GICS Sub-Industry`

If the file is missing, you can download a compatible constituent list from:

`https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv`

and save it as `data/sp500_tickers.csv`.

### 4. Run the app

```bash
streamlit run app.py
```

If `streamlit` is not on your shell path:

```bash
python -m streamlit run app.py
```

On first launch, the app will fetch remote market data and write local cache files under `data/`.

## Using The Dashboard

### Universe Filters

- `GICS Sector`: include one or more sectors, or leave on `(All)`
- `GICS Sub-Industry`: narrower industry-level filtering
- `Market Cap Size`: `Small`, `Mid`, `Large`
- `Top-N by market cap`: keeps the largest names after filtering
- `Min data coverage`: drops assets with too many missing observations in the selected return window

### Time Window

- `Horizon`: one of `1m`, `3m`, `6m`, `1y`, `5y`
- `As-of Date`: automatically rolled back to the previous business day

### Optimization Controls

- `Portfolio type`
  - `Long-only`
  - `Allow shorting`
- `Max weight per asset (%)`: upper bound applied to each name
- `Leverage cap`: available when shorting is enabled

### Estimator Controls

- `Covariance`
  - `Ledoit-Wolf`
  - `Sample`
- `Mean`
  - `Sample`
  - `EWMA`
- `EWMA span (days)`: only shown when the EWMA mean is selected

## Output Panels

- `Efficient Frontier`
  - frontier portfolios across a target-return grid
  - individual assets plotted as risk/return points
  - minimum-variance portfolio
  - tangency portfolio
  - selected frontier point
- `Portfolio Weights`
  - weights for the selected frontier point
- `Return Correlation`
  - capped to the top 50 assets by realized volatility for readability
- `Summary Cards`
  - asset count, window, risk-free rate, estimators, and portfolio constraints

## Project Layout

```text
mean-variance-frontier/
├── app.py
├── README.md
├── requirements.txt
├── data/
│   └── sp500_tickers.csv
└── src/
    ├── __init__.py
    ├── data.py
    ├── optimizer.py
    ├── returns.py
    └── ui.py
```

Module responsibilities:

- `app.py`: Streamlit entrypoint and end-to-end orchestration
- `src/data.py`: ticker loading, price download, caching, risk-free-rate lookup, market-cap lookup
- `src/returns.py`: return calculation and estimator logic
- `src/optimizer.py`: constrained quadratic optimization with `cvxpy`
- `src/ui.py`: Plotly figure builders and Streamlit summary cards

## Cache Files

During normal use, the app may create:

- `data/prices.parquet`
- `data/dgs3mo.parquet`

These are local caches and can be deleted safely if you want the app to refetch fresh data.

## Failure Modes And Limitations

- remote data providers can fail, throttle, or return partial data
- historical constituent membership is not modeled; the universe uses the current constituent file
- market-cap filters use latest available values, not point-in-time values
- optimization can become infeasible under tight weight caps or aggressive filters
- sample estimates can be unstable for short windows or small universes
- if FRED retrieval fails, the app falls back to `0.0` as the risk-free rate

## Development Notes

The codebase is intentionally compact. If you want to extend it, high-value next steps are:

- add tests around estimator and optimizer behavior
- make data sources configurable
- persist point-in-time constituent snapshots
- add transaction-cost or turnover-aware constraints
- support alternative expected-return models

## License

MIT
