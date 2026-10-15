import sqlite3

import pandas as pd

from marketmind.timeutil import to_utc

COLS = ["id", "source", "title", "summary", "published_at", "available_at", "symbols"]


class PointInTimeNews:
    def __init__(self, df: pd.DataFrame):
        df = df.copy()
        for c in COLS:
            if c not in df.columns:
                df[c] = None
        df["available_at"] = pd.to_datetime(df["available_at"], utc=True)
        df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
        self._df = df.sort_values("available_at").reset_index(drop=True)

    @classmethod
    def from_sqlite(cls, conn: sqlite3.Connection) -> "PointInTimeNews":
        n = pd.read_sql_query("SELECT id, source, title, summary, published_at, available_at FROM news", conn)
        e = pd.read_sql_query("SELECT news_id, symbol FROM news_entities", conn)
        sym = e.groupby("news_id")["symbol"].apply(list)
        n["symbols"] = n["id"].map(sym).apply(lambda x: x if isinstance(x, list) else [])
        return cls(n)

    def __len__(self) -> int:
        return len(self._df)

    def available(self, as_of, lookback_hours=None) -> pd.DataFrame:
        """Articles with available_at <= as_of (and inside the lookback window, if given)."""
        as_of = to_utc(as_of)
        hi = self._df["available_at"].searchsorted(as_of, side="right")
        lo = 0
        if lookback_hours is not None:
            lo = self._df["available_at"].searchsorted(as_of - pd.Timedelta(hours=lookback_hours), side="left")
        return self._df.iloc[lo:hi].copy()

    def for_symbol(self, symbol: str, as_of, lookback_hours=None) -> pd.DataFrame:
        a = self.available(as_of, lookback_hours)
        return a[a["symbols"].apply(lambda s: symbol in s)]