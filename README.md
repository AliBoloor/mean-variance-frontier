# Mean-Variance Efficient Frontier Dashboard

An interactive Python dashboard to visualize and explore the mean-variance efficient frontier for a filtered S&P 500 stock universe.

## Features

- **Universe**: S&P 500 constituents with GICS sector/industry filters and market-cap size buckets
- **Data**: Adjusted close daily prices (2000–present) from Yahoo Finance, cached locally in Parquet
- **Risk-free rate**: FRED DGS3MO (3-month Treasury) via pandas-datareader
- **Optimization**: cvxpy-based QP for min-variance, efficient frontier, and tangency (max-Sharpe) portfolios
- **Estimators**: Ledoit-Wolf vs sample covariance; sample mean vs EWMA mean
- **Views**: Efficient frontier chart, portfolio weights bar chart, correlation heatmap, summary cards

## Setup

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate   # Linux/macOS
# or: venv\Scripts\activate   # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Ticker metadata

Ensure `data/sp500_tickers.csv` exists. The project includes a download step; if missing, fetch from:

```
https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv
```

and save as `data/sp500_tickers.csv`. Expected columns: `Symbol`, `Security`, `GICS Sector`, `GICS Sub-Industry`.

### 4. (Optional) FRED API

`pandas_datareader` fetches FRED data without an API key. If rate-limited, you can use `fredapi` with a free FRED API key and adjust `src/data.py` accordingly.

## Run

```bash
streamlit run app.py
```

Or, if `streamlit` is not on your PATH:

```bash
python -m streamlit run app.py
```

The app will open in your browser. On first run it will fetch price data and cache it under `data/`.

## Controls

| Control | Description |
|--------|-------------|
| **GICS Sector / Sub-Industry** | Filter tickers by sector/industry (handles missing values) |
| **Market Cap Size** | Small (<$2B), Mid ($2–10B), Large (>$10B) |
| **Horizon** | Trailing window: 1m, 3m, 6m, 1y, 5y |
| **As-of Date** | Snap to previous trading day |
| **Long-only** | Enforce non-negative weights (default ON) |
| **Max weight per asset** | Cap per-asset weight (default 5%) |
| **Allow shorting** | Enable negative weights with leverage cap |
| **Covariance** | Ledoit-Wolf (default) or sample |
| **Mean** | Sample (default) or EWMA |
| **Top-N** | Limit universe to top-N by market cap (default 100) |
| **Coverage** | Min % of days with valid prices (default 80%) |

## Outputs

- **Main chart**: Efficient frontier curve, individual assets, min-variance and tangency portfolios, selectable frontier point
- **Portfolio weights**: Bar chart for the selected frontier point
- **Correlation heatmap**: Return correlations (top 50 assets by variance for readability)
- **Summary cards**: Number of assets, window dates, risk-free rate, estimators, constraints

## Project structure

```
mean-variance-frontier/
├── app.py              # Streamlit entrypoint
├── requirements.txt
├── README.md
├── data/
│   ├── sp500_tickers.csv   # S&P 500 constituents + GICS
│   ├── prices.parquet     # Cached Yahoo prices
│   └── dgs3mo.parquet     # Cached FRED DGS3MO
└── src/
    ├── data.py         # Price fetching, caching, FRED, metadata
    ├── returns.py      # Log returns, estimators (LW, EWMA)
    ├── optimizer.py    # cvxpy QP, frontier, tangency
    └── ui.py           # Plotly charts, summary cards
```

## License

MIT
