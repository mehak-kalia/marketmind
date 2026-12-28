"""Price-history strategies: classic algo-trading rules that use only PREVIOUS prices.

Indicators are computed once per stock with causal windows (a value on day i depends only on days <= i) and read at
the last bar before the decision date, so nothing from the future can leak in. tests/test_quant.py proves it by
changing every future price and checking that the decisions do not move.

Each rule returns a score in [-1, 1]. The engine is long-only, so strategies emit only positive scores; the signed
score is what the app uses to say "rise" or "fall".
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from marketmind.strategy import DecisionContext, Signal

MIN_BARS = 120          # enough history for the 100-day average and indicator warm-up
_CACHE: dict = {}


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up, dn = d.clip(lower=0), (-d).clip(lower=0)
    au, ad = up.ewm(alpha=1 / n, adjust=False).mean(), dn.ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + au / ad.replace(0, np.nan))


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    r = c.pct_change()
    out = pd.DataFrame(index=df.index)
    out["close"] = c
    out["ret5"], out["ret20"], out["ret60"] = c.pct_change(5), c.pct_change(20), c.pct_change(60)
    out["ret_mom"] = c.shift(5) / c.shift(90) - 1            # 90-day return skipping the latest week
    out["vol60"] = r.rolling(60).std().clip(lower=0.004)      # typical daily move
    for n in (20, 50, 100):
        out[f"sma{n}"] = c.rolling(n).mean()
    out["ema20"], out["ema50"] = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    out["macd"], out["macd_sig"] = macd, macd.ewm(span=9, adjust=False).mean()
    out["rsi14"] = rsi(c)
    out["atr_pct"] = atr(df) / c
    sd20 = c.rolling(20).std()
    out["z20"] = (c - out["sma20"]) / sd20.replace(0, np.nan)
    out["hi55"] = df["high"].shift(1).rolling(55).max()       # highest high of the 55 bars BEFORE each bar
    out["lo55"] = df["low"].shift(1).rolling(55).min()
    return out


def row_for(view, symbol: str):
    """Indicator row for the last bar before the decision date, or None when there is too little history."""
    cut = view.n_visible(symbol)
    if cut < MIN_BARS:
        return None
    df = view.full(symbol)
    key = (symbol, id(df), len(df))
    ind = _CACHE.get(key)
    if ind is None:
        if len(_CACHE) > 400:
            _CACHE.clear()
        ind = _CACHE[key] = indicators(df)
    r = ind.iloc[cut - 1]
    return r if not r[["ret20", "ret60", "vol60", "sma50", "rsi14"]].isna().any() else None


def _tanh(x: float) -> float:
    return float(math.tanh(x))


def trend_score(r) -> float:
    """Volatility-adjusted momentum: how many 'typical moves' the stock has travelled over 20 and 60 days."""
    v = float(r["vol60"])
    raw = 0.6 * float(r["ret20"]) / (v * math.sqrt(20)) + 0.4 * float(r["ret60"]) / (v * math.sqrt(60))
    return _tanh(raw / 1.5)


def describe(r) -> dict:
    """Plain numbers for the interface."""
    return {"close": float(r["close"]), "ret5": float(r["ret5"]), "ret20": float(r["ret20"]), "ret60": float(r["ret60"]),
            "rsi14": float(r["rsi14"]), "dist_sma50": float(r["close"] / r["sma50"] - 1),
            "vol_ann": float(r["vol60"] * math.sqrt(252)), "z20": None if pd.isna(r["z20"]) else float(r["z20"]),
            "trend_score": trend_score(r)}


class _Ranked:
    """Shared plumbing: score every stock, keep the strongest positive ones."""
    name = "ranked"
    default_hold = 10
    top_k = 5

    def score(self, r):                      # -> float or None
        raise NotImplementedError

    def generate(self, ctx: DecisionContext):
        out = []
        for sym in ctx.universe:
            r = row_for(ctx.market, sym)
            if r is None:
                continue
            sc = self.score(r)
            if sc is not None and sc > 0:
                out.append(Signal(symbol=sym, score=float(sc), confidence=min(1.0, 0.5 + 0.5 * sc),
                                  evidence=[{"rule": self.name, **{k: round(float(r[k]), 4) for k in ("close", "rsi14", "ret20")}}]))
        out.sort(key=lambda s: s.score, reverse=True)
        return out[: self.top_k]


class PriceTrend(_Ranked):
    name = "price_trend"
    default_hold = 10

    def score(self, r):
        s = trend_score(r)
        return s if (s > 0 and r["close"] > r["sma50"]) else None


class MACross(_Ranked):
    """Buy while the fast average is above the slow one; stronger the wider the gap, in units of daily volatility."""
    default_hold = 10

    def __init__(self, kind: str = "sma", fast: int = 20, slow: int = 50):
        self.kind, self.fast, self.slow = kind, fast, slow
        self.name = f"{kind}_cross_{fast}_{slow}"

    def score(self, r):
        f, s = float(r[f"{self.kind}{self.fast}"]), float(r[f"{self.kind}{self.slow}"])
        gap = f / s - 1
        return _tanh(gap / (3 * float(r["vol60"]))) if gap > 0 and r["close"] > s else None


class EMACross(MACross):
    def __init__(self):
        super().__init__("ema", 20, 50)


class MACD(_Ranked):
    name = "macd"
    default_hold = 7

    def score(self, r):
        hist = float(r["macd"] - r["macd_sig"])
        if hist > 0 and r["macd"] > 0:
            return _tanh(hist / float(r["close"]) / float(r["vol60"]) * 2)
        return None


class Breakout55(_Ranked):
    """New high: the last close is above the highest high of the 55 bars before it."""
    name = "breakout_55"
    default_hold = 10

    def score(self, r):
        if r["close"] > r["hi55"]:
            return float(np.clip(0.5 + _tanh((r["close"] / r["hi55"] - 1) / float(r["vol60"])), 0, 1))
        return None


class RSIReversion(_Ranked):
    """Buy a sharp drop in an otherwise rising stock (above its 100-day average), expecting a bounce."""
    name = "rsi_reversion"
    default_hold = 3

    def score(self, r):
        if r["rsi14"] < 35 and r["close"] > r["sma100"]:
            return float(np.clip((45 - r["rsi14"]) / 20, 0, 1))
        return None


class BollingerReversion(_Ranked):
    name = "bollinger_reversion"
    default_hold = 5

    def score(self, r):
        z = r["z20"]
        if not pd.isna(z) and z < -2 and r["close"] > r["sma100"]:
            return float(np.clip((-z - 1.0) / 1.5, 0, 1))
        return None


class MomentumRotation(_Ranked):
    """Hold the strongest stocks by 90-day return (skipping the latest week), refreshed at every exit."""
    name = "momentum_rotation"
    default_hold = 20

    def score(self, r):
        v = float(r["vol60"])
        m = float(r["ret_mom"]) / (v * math.sqrt(85))
        return _tanh(m / 1.5) if m > 0 else None


class HybridNewsPrice:
    """The news signal, checked against the price trend.

    final = 0.6 * news score + 0.4 * price trend score. A stock whose news is good but whose price is falling
    has its score cut (often below the risk gate's minimum); when both point the same way, confidence rises.
    Only stocks with verified news are traded: price alone never opens a position here.
    """
    default_hold = 5

    def __init__(self, event_strategy, w_news: float = 0.6, w_price: float = 0.4):
        self.inner, self.w_news, self.w_price = event_strategy, w_news, w_price
        self.name = event_strategy.name.replace("grounded_agent", "hybrid_news_price")
        self.audit, self.counts = event_strategy.audit, event_strategy.counts

    def generate(self, ctx: DecisionContext):
        out = []
        for sig in self.inner.generate(ctx):
            r = row_for(ctx.market, sig.symbol)
            if r is None:
                continue
            p = trend_score(r)
            final = self.w_news * sig.score + self.w_price * p
            agree = (sig.score > 0) == (p > 0)
            conf = float(np.clip(sig.confidence + (0.15 if agree else -0.15), 0, 1))
            out.append(Signal(symbol=sig.symbol, score=float(final), confidence=conf, evidence=sig.evidence,
                              meta={**sig.meta, "news_score": sig.score, "price_score": p, "agree": agree}))
        return out
