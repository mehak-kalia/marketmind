from __future__ import annotations

import numpy as np

from marketmind.strategy import DecisionContext, Signal

POSITIVE = {
    "surge", "surges", "jump", "jumps", "rally", "rallies", "gain", "gains", "beat", "beats", "record",
    "upgrade", "upgrades", "strong", "profit", "growth", "win", "wins", "order", "approval", "approves",
    "boost", "soar", "soars", "outperform", "bullish", "expansion", "dividend", "buyback",
}
NEGATIVE = {
    "plunge", "plunges", "fall", "falls", "slump", "slumps", "miss", "misses", "downgrade", "downgrades",
    "weak", "loss", "losses", "probe", "fraud", "penalty", "ban", "raid", "cut", "cuts", "default",
    "bearish", "recall", "lawsuit", "resigns", "slide", "slides", "crash", "warning",
}


def lexicon_score(text: str):
    words = [w.strip(".,:;!?\"'()[]").lower() for w in text.split()]
    p = sum(w in POSITIVE for w in words)
    n = sum(w in NEGATIVE for w in words)
    return ((p - n) / (p + n)) if (p + n) else 0.0, p + n


class NaiveSentiment:
    name = "naive_sentiment"

    def __init__(self, min_hits: int = 1):
        self.min_hits = min_hits

    def generate(self, ctx: DecisionContext):
        art = ctx.news.available(ctx.decision_ts, ctx.lookback_hours)
        out = []
        if art.empty:
            return out
        per_symbol = {}
        for _, a in art.iterrows():
            score, hits = lexicon_score(f"{a['title']} {a['summary'] or ''}")
            if hits < self.min_hits:
                continue
            for s in a["symbols"]:
                per_symbol.setdefault(s, []).append((a["id"], score))
        for sym, items in per_symbol.items():
            if sym not in ctx.universe:
                continue
            mean = float(np.mean([sc for _, sc in items]))
            out.append(Signal(symbol=sym, score=mean, confidence=min(1.0, 0.5 + 0.25 * len(items)),
                              evidence=[{"article_id": i, "score": sc} for i, sc in items],
                              meta={"n_articles": len(items)}))
        return out


class Momentum:
    name = "momentum_20d"

    def __init__(self, lookback: int = 20, top_k: int = 5):
        self.lookback, self.top_k = lookback, top_k

    def generate(self, ctx: DecisionContext):
        scored = []
        for sym in ctx.universe:
            b = ctx.market.bars(sym, self.lookback + 1)
            if len(b) < self.lookback + 1:
                continue
            scored.append((sym, float(b["close"].iloc[-1] / b["close"].iloc[0] - 1)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [Signal(symbol=s, score=float(np.clip(r * 5, -1, 1)), confidence=1.0,
                       evidence=[{"lookback_return": r}]) for s, r in scored[: self.top_k] if r > 0]


from marketmind.quant import (MACD, Breakout55, BollingerReversion, EMACross, MACross, MomentumRotation,  # noqa: E402
                              PriceTrend, RSIReversion)

REGISTRY = {"naive_sentiment": NaiveSentiment, "momentum": Momentum, "price_trend": PriceTrend,
            "sma_cross": MACross, "ema_cross": EMACross, "macd": MACD, "breakout_55": Breakout55,
            "rsi_reversion": RSIReversion, "bollinger_reversion": BollingerReversion,
            "momentum_rotation": MomentumRotation}
