"""Price strategies: no look-ahead, they actually trade, and the news+price blend behaves."""
import copy

import numpy as np
import pandas as pd
import pytest

from marketmind import quant
from marketmind import services as S
from marketmind.baselines import REGISTRY
from marketmind.config import load_config
from marketmind.engine import BacktestEngine
from marketmind.pit import PointInTimeNews
from marketmind.strategy import DecisionContext, MarketView
from marketmind.synthetic import make_synthetic_world
from marketmind.timeutil import decision_ts

PRICE_RULES = ["price_trend", "sma_cross", "ema_cross", "macd", "breakout_55", "rsi_reversion",
               "bollinger_reversion", "momentum_rotation"]


@pytest.fixture(scope="module")
def world():
    uni, prices, news = make_synthetic_world(n_symbols=12, n_days=360, seed=3, start="2025-01-01")
    return prices, PointInTimeNews(news)


def _ctx(prices, news, date):
    cfg = load_config()
    return DecisionContext(date=pd.Timestamp(date), decision_ts=decision_ts(pd.Timestamp(date), cfg),
                           market=MarketView(prices, date), news=news, universe=list(prices), held=set())


@pytest.mark.parametrize("rule", PRICE_RULES)
def test_future_prices_cannot_change_todays_signals(world, rule):
    prices, news = world
    date = sorted(next(iter(prices.values())).index)[250]
    base = [(s.symbol, round(s.score, 9)) for s in REGISTRY[rule]().generate(_ctx(prices, news, date))]
    quant._CACHE.clear()
    wrecked = {}
    for sym, df in prices.items():
        d = df.copy()
        later = d.index >= pd.Timestamp(date)
        d.loc[later, ["open", "high", "low", "close"]] *= np.random.default_rng(1).uniform(0.2, 5, later.sum())[:, None]
        wrecked[sym] = d
    after = [(s.symbol, round(s.score, 9)) for s in REGISTRY[rule]().generate(_ctx(wrecked, news, date))]
    quant._CACHE.clear()
    assert base == after


@pytest.mark.parametrize("rule", ["price_trend", "sma_cross", "macd", "breakout_55", "bollinger_reversion", "momentum_rotation"])
def test_rules_trade_through_the_engine(world, rule):
    prices, news = world
    cfg = copy.deepcopy(load_config())
    strat = REGISTRY[rule]()
    cfg["backtest"].update(hold_days=strat.default_hold, start="2025-07-01")
    res = BacktestEngine(cfg, prices, news, strat).run()
    assert res.metrics["n_trades"] > 0 and res.metrics["total_costs"] > 0


def test_scores_are_bounded_and_long_only(world):
    prices, news = world
    date = sorted(next(iter(prices.values())).index)[300]
    for rule in PRICE_RULES:
        for s in REGISTRY[rule]().generate(_ctx(prices, news, date)):
            assert 0 < s.score <= 1 and 0.5 <= s.confidence <= 1


def test_hybrid_cuts_news_when_price_disagrees():
    from marketmind.quant import HybridNewsPrice
    from marketmind.strategy import Signal

    class FakeNews:                      # one positive news signal on every stock
        name, audit, counts = "grounded_agent@x", [], {}

        def generate(self, ctx):
            return [Signal(symbol=s, score=0.65, confidence=0.75) for s in ctx.universe]

    uni, prices, news = make_synthetic_world(n_symbols=10, n_days=300, seed=5, start="2025-01-01")
    date = sorted(next(iter(prices.values())).index)[250]
    sigs = HybridNewsPrice(FakeNews()).generate(_ctx(prices, PointInTimeNews(news), date))
    assert sigs
    for s in sigs:
        assert s.meta["agree"] == (s.meta["price_score"] > 0)
        assert s.score == pytest.approx(0.6 * 0.65 + 0.4 * s.meta["price_score"])
    agree = [s for s in sigs if s.meta["agree"]]
    clash = [s for s in sigs if not s.meta["agree"]]
    if agree and clash:
        assert min(s.confidence for s in agree) > max(s.confidence for s in clash)


def test_services_outlook_modes_and_runs():
    w = S.get_world("demo")
    S.start_extraction("demo", "rule-demo", limit=5000)
    import time
    while S.current_job()["state"] in ("starting", "running"):
        time.sleep(0.2)
    for mode in ("news", "price", "combined"):
        o = S.outlook("demo", "rule-demo", mode=mode)
        assert o["mode"] == mode
        assert all(s["score"] > 0 for s in o["rises"]) and all(s["score"] < 0 for s in o["falls"])
    price = S.outlook("demo", "rule-demo", mode="price")
    assert price["rises"] or price["falls"]            # price history always gives something to say
    r = S.run_backtest("demo", "hybrid_news_price", "rule-demo", {"end": "2025-12-31"})
    assert r["hold_days"] == 5 and r["audit_available"]  # default hold applied; gate audit still works
    S.delete_run("demo", r["run_id"])
