from dataclasses import dataclass, field

import pandas as pd

from marketmind.pit import PointInTimeNews


@dataclass
class Signal:
    symbol: str
    score: float                 # [-1, 1]; the engine is long-only, so >0 means buy
    confidence: float = 1.0      # [0, 1]
    evidence: list = field(default_factory=list)   # citations: article ids, precedents, ...
    meta: dict = field(default_factory=dict)       # free-form (e.g. the agent's rationale)


class MarketView:
    """Price history visible at decision time: bars strictly BEFORE the trading date."""

    def __init__(self, prices: dict, date):
        self._prices = prices
        self.date = pd.Timestamp(date)

    def symbols(self) -> list:
        return list(self._prices)

    def bars(self, symbol: str, n=None) -> pd.DataFrame:
        df = self._prices[symbol]
        cut = df.index.searchsorted(self.date, side="left")
        out = df.iloc[:cut]
        return out.iloc[-n:] if n else out


@dataclass
class DecisionContext:
    date: pd.Timestamp                # trading date the orders are for (filled at its open)
    decision_ts: pd.Timestamp         # UTC; only information with available_at <= this is usable
    market: MarketView
    news: PointInTimeNews
    universe: list
    held: set
    lookback_hours: float = 24.0