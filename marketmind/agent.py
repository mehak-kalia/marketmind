"""Event-driven strategies: the grounded agent and its ablations. They plug into the same engine as the baselines.

grounded_agent   an article may only move a stock if the model's quote is really in the article (quote_ok == 1)
ungrounded_llm   same events, but the quote is never checked: the ablation that isolates the gate's effect
control          grounded_agent with events attached to the WRONG company (entity swap). It should find no edge;
                 if it does, the "signal" is an artefact of something other than the news.

Every article the strategy looks at leaves a row in `audit` (what it was, what the gate decided, why), so the
rejected items can be studied afterwards, not only the trades.
"""
from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pandas as pd

from marketmind.strategy import DecisionContext, Signal

MAG = {"low": 0.35, "medium": 0.65, "high": 0.95}
DIR = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}


class EventStrategy:
    def __init__(self, events: pd.DataFrame, name: str, grounded: bool = True, swap_entities: bool = False,
                 seed: int = 7):
        self.name = name
        self.grounded = grounded
        self.audit: list = []
        self.counts: Counter = Counter()
        self._ev = {}
        for r in events.itertuples(index=False):
            self._ev[(r.news_id, r.symbol)] = r
        self.swap = swap_entities                           # negative control: judge the right article, wrong company
        self.seed = seed

    def _swap_target(self, news_id, orig, universe):
        others = sorted(u for u in universe if u != orig)
        if not others:
            return orig
        return random.Random(f"{self.seed}|{news_id}|{orig}").choice(others)

    def _judge(self, ev):
        """-> (status, score). status explains the gate's decision; score is 0 unless the item can move the stock."""
        if ev.subject != "main_subject":
            return "skip:not_main_subject", 0.0
        if self.grounded:
            if ev.quote_ok == 0:
                return "blocked:quote_not_in_article", DIR.get(ev.direction, 0) * MAG.get(ev.magnitude, 0)
            if ev.quote_ok == -1:
                return "abstain:no_quote", 0.0
        d = DIR.get(ev.direction, 0.0)
        if d == 0.0:
            return "skip:neutral", 0.0
        return "used", d * MAG.get(ev.magnitude, 0.3)

    def generate(self, ctx: DecisionContext):
        art = ctx.news.available(ctx.decision_ts, ctx.lookback_hours)
        per_symbol: dict = {}
        for a in art.itertuples(index=False):
            for orig in a.symbols:
                ev = self._ev.get((a.id, orig))
                if ev is None:
                    self.counts["no_event_yet"] += 1
                    continue
                sym = self._swap_target(a.id, orig, ctx.universe) if self.swap else orig
                if sym not in ctx.universe:
                    continue
                status, score = self._judge(ev)
                self.counts[status] += 1
                self.audit.append({
                    "date": str(pd.Timestamp(ctx.date).date()), "available_at": str(a.available_at), "symbol": sym, "news_id": a.id, "title": a.title,
                    "status": status, "quote": ev.evidence_quote, "quote_ok": int(ev.quote_ok),
                    "direction": ev.direction, "magnitude": ev.magnitude, "event_type": ev.event_type,
                    "item_score": score if status in ("used", "blocked:quote_not_in_article") else 0.0})
                if status == "used":
                    per_symbol.setdefault(sym, []).append((a.id, score, ev))
        out = []
        for sym, items in per_symbol.items():
            mean = float(np.mean([s for _, s, _ in items]))
            out.append(Signal(
                symbol=sym, score=mean, confidence=min(1.0, 0.5 + 0.25 * len(items)),
                evidence=[{"article_id": i, "quote": e.evidence_quote, "quote_ok": int(e.quote_ok),
                           "event_type": e.event_type, "direction": e.direction, "magnitude": e.magnitude}
                          for i, _, e in items],
                meta={"n_articles": len(items)}))
        return out


def build_event_strategy(kind: str, events: pd.DataFrame, model: str) -> EventStrategy:
    tag = model.replace(":", "-").replace("/", "-")
    if kind == "grounded_agent":
        return EventStrategy(events, f"grounded_agent@{tag}", grounded=True)
    if kind == "ungrounded_llm":
        return EventStrategy(events, f"ungrounded_llm@{tag}", grounded=False)
    if kind == "entity_swap_control":
        return EventStrategy(events, f"entity_swap_control@{tag}", grounded=True, swap_entities=True)
    raise ValueError(f"unknown event strategy: {kind}")


EVENT_KINDS = ["grounded_agent", "ungrounded_llm", "entity_swap_control"]
