from pathlib import Path

import pandas as pd
import yfinance as yf

PRICES_DIR = Path("data/prices")
OHLCV = ["open", "high", "low", "close", "volume"]


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a yfinance frame: flat lowercase columns, plain dates, no duplicates."""
    if isinstance(df.columns, pd.MultiIndex):          # newer yfinance returns two-level columns
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[OHLCV].dropna(subset=["open", "close"])
    idx = pd.to_datetime(df.index)
    df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    df.index.name = "date"
    return df[~df.index.duplicated(keep="last")].sort_index()


def download_symbol(symbol: str, yf_symbol: str, start: str = "2022-01-01") -> pd.DataFrame:
    """Full re-download, saved to data/prices/<symbol>.csv.

    Prices are split/dividend adjusted. A full refresh each time keeps the adjustment
    consistent across the whole history (patching only recent days would not).
    """
    raw = yf.download(yf_symbol, start=start, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"no data returned for {yf_symbol}")
    df = _normalise(raw)
    PRICES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PRICES_DIR / f"{symbol}.csv")
    return df


def load_prices(symbols: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for s in symbols:
        p = PRICES_DIR / f"{s}.csv"
        if p.exists():
            out[s] = _normalise(pd.read_csv(p, index_col=0, parse_dates=True))
    return out