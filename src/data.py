"""Download the price data once and build the daily returns."""

from pathlib import Path

import pandas as pd

START = "2006-01-01"
TICKERS = ("^GSPC", "SPY", "TLT")
WEIGHTS = {"SPY": 0.60, "TLT": 0.40}
CACHE = Path(__file__).resolve().parents[1] / "data" / "market_data.csv"


def download_prices(start=START):
    import yfinance as yf  # only needed for the first download

    end = pd.Timestamp.today().strftime("%Y-%m-%d")  # end date is not included, so no half-finished day
    raw = yf.download(list(TICKERS), start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data.")
    prices = raw["Close"][list(TICKERS)].dropna(how="all")
    missing = [t for t in TICKERS if prices[t].notna().sum() < 4000]
    if missing:
        raise RuntimeError(f"Incomplete download for {missing}; cache not written.")
    prices.index.name = "Date"
    return prices


def load_prices(path=CACHE, refresh=False):
    if refresh or not path.exists():
        prices = download_prices()
        path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(path)
    return pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()


def build_returns(prices):
    spx = prices["^GSPC"].dropna()
    pair = prices[list(WEIGHTS)].dropna()
    spx_ret = (spx / spx.shift(1) - 1).dropna()
    pair_ret = (pair / pair.shift(1) - 1).dropna()
    port = sum(pair_ret[t] * w for t, w in WEIGHTS.items())
    return {"SP500": spx_ret.rename("SP500"), "Portfolio_60_40": port.rename("Portfolio_60_40")}


if __name__ == "__main__":
    px = load_prices(refresh=True)
    print(f"Saved {len(px)} rows ({px.index[0].date()} to {px.index[-1].date()}) to {CACHE}")
