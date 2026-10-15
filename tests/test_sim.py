import numpy as np
import pandas as pd
import pytest

from marketmind.config import load_config
from marketmind.costs import CostModel
from marketmind.engine import BacktestEngine
from marketmind.metrics import compute_metrics, max_drawdown
from marketmind.pit import PointInTimeNews
from marketmind.risk import PortfolioState, RiskGate
from marketmind.strategy import Signal


@pytest.fixture()
def cfg():
    c = load_config()
    c["backtest"].update(start="2023-01-01", end=None, hold_days=1, mode="delivery", slippage_bps=0)
    return c


def empty_news():
    return PointInTimeNews(pd.DataFrame(columns=["id", "title", "summary", "published_at", "available_at", "symbols"]))


# ---- costs
def test_delivery_costs_hand_computed(cfg):
    cm = CostModel.from_config(cfg)
    buy = cm.compute("buy", 100_000.0, "delivery")
    assert buy["brokerage"] == 0
    assert buy["stt"] == pytest.approx(100.0)            # 0.1%
    assert buy["stamp"] == pytest.approx(15.0)           # 0.015%
    assert buy["exchange"] == pytest.approx(2.97)        # 0.00297%
    assert buy["gst"] == pytest.approx(0.18 * (2.97 + 0.1))
    sell = cm.compute("sell", 100_000.0, "delivery")
    assert sell["stt"] == pytest.approx(100.0) and sell["stamp"] == 0
    assert sell["dp"] == pytest.approx(15.34)


def test_intraday_costs(cfg):
    cm = CostModel.from_config(cfg)
    buy, sell = cm.compute("buy", 1_000_000, "intraday"), cm.compute("sell", 1_000_000, "intraday")
    assert buy["stt"] == 0 and sell["stt"] == pytest.approx(250.0)
    assert buy["brokerage"] == pytest.approx(20.0)       # 0.03% = 300, capped at 20
    assert sell["dp"] == 0


# ---- metrics
def test_max_drawdown_known_series():
    assert max_drawdown(pd.Series([100, 120, 90, 110, 60, 80.0])) == pytest.approx(60 / 120 - 1)


def test_metrics_constant_growth():
    idx = pd.bdate_range("2024-01-01", periods=252)
    eq = pd.Series(1_000_000 * (1.0005) ** np.arange(1, 253), index=idx)
    m = compute_metrics(eq, 1_000_000)
    assert m["total_return"] == pytest.approx(1.0005 ** 252 - 1)
    assert m["max_drawdown"] == 0


# ---- risk gate
def _state(**kw):
    base = dict(equity=1_000_000, cash=1_000_000, gross_value=0, n_positions=0, held=set(),
                new_trades_today=0, peak_equity=1_000_000)
    base.update(kw)
    return PortfolioState(**base)


def test_risk_gate_blocks_and_scales(cfg):
    g = RiskGate(cfg["risk"])
    ok = g.check(Signal("A", 0.8, 1.0), _state(), ann_vol=0.25, adv_value=5e8)
    assert ok.allowed and ok.notional == pytest.approx(1_000_000 * 0.05 * 0.8)
    assert not g.check(Signal("A", -0.8, 1.0), _state(), 0.25, 5e8).allowed           # long only
    assert not g.check(Signal("A", 0.1, 1.0), _state(), 0.25, 5e8).allowed            # weak score
    assert not g.check(Signal("A", 0.8, 0.2), _state(), 0.25, 5e8).allowed            # low confidence
    assert not g.check(Signal("A", 0.8, 1.0), _state(held={"A"}), 0.25, 5e8).allowed
    assert not g.check(Signal("A", 0.8, 1.0), _state(n_positions=10), 0.25, 5e8).allowed
    assert not g.check(Signal("A", 0.8, 1.0), _state(new_trades_today=5), 0.25, 5e8).allowed
    assert not g.check(Signal("A", 0.8, 1.0), _state(equity=800_000), 0.25, 5e8).allowed   # drawdown halt
    assert not g.check(Signal("A", 0.8, 1.0), _state(), ann_vol=0.9, adv_value=5e8).allowed
    assert not g.check(Signal("A", 0.8, 1.0), _state(), ann_vol=None, adv_value=None).allowed
    small = g.check(Signal("A", 1.0, 1.0), _state(), 0.25, adv_value=1_000_000)       # 1% of 1M = 10k
    assert small.allowed and small.notional == pytest.approx(10_000)


# ---- point-in-time news
def test_pit_news_is_strict_on_availability():
    t0 = pd.Timestamp("2024-01-10 03:30", tz="UTC")
    df = pd.DataFrame({
        "id": ["before", "exact", "after"], "source": "x", "title": "a", "summary": "",
        "published_at": [t0 - pd.Timedelta(hours=2), t0, t0 + pd.Timedelta(seconds=1)],
        "available_at": [t0 - pd.Timedelta(hours=2), t0, t0 + pd.Timedelta(seconds=1)],
        "symbols": [["A"], ["A"], ["A"]],
    })
    pit = PointInTimeNews(df)
    assert set(pit.available(t0)["id"]) == {"before", "exact"}           # <= allowed, > never
    assert set(pit.available(t0, lookback_hours=1)["id"]) == {"exact"}   # lookback window respected
    assert set(pit.for_symbol("B", t0)["id"]) == set()


def test_pit_accepts_the_sqlite_timestamp_format():
    df = pd.DataFrame({"id": ["a"], "available_at": ["2026-10-09T03:30:00Z"], "published_at": [None],
                       "symbols": [["X"]], "title": ["t"], "summary": [""], "source": ["s"]})
    assert len(PointInTimeNews(df).available(pd.Timestamp("2026-10-09 03:30", tz="UTC"))) == 1


# ---- no look-ahead (structural)
def _walk(n, seed, start=100.0):
    rng = np.random.default_rng(seed)
    close = start * np.cumprod(1 + rng.normal(0, 0.01, n))
    opn = np.r_[start, close[:-1]] * (1 + rng.normal(0, 0.002, n))
    return pd.DataFrame({"open": opn, "high": np.maximum(opn, close) * 1.002, "low": np.minimum(opn, close) * 0.998,
                         "close": close, "volume": 5_000_000}, index=pd.bdate_range("2023-01-02", periods=n))


class _Spy:
    name = "spy"

    def __init__(self):
        self.checked = 0

    def generate(self, ctx):
        for s in ctx.universe:
            bars = ctx.market.bars(s)
            if len(bars):
                assert bars.index.max() < ctx.date            # never sees today's or later bars
            self.checked += 1
        seen = ctx.news.available(ctx.decision_ts)
        if len(seen):
            assert seen["available_at"].max() <= ctx.decision_ts
        return []


def test_strategy_never_sees_future(cfg):
    prices = {f"S{i}": _walk(150, i) for i in range(4)}
    pub = pd.Timestamp("2023-03-01 11:00", tz="Asia/Kolkata").tz_convert("UTC")   # after the 09:00 decision time
    news = PointInTimeNews(pd.DataFrame({"id": ["late"], "source": "x", "title": "t", "summary": "",
                                         "published_at": [pub], "available_at": [pub], "symbols": [["S0"]]}))
    spy = _Spy()
    BacktestEngine(cfg, prices, news, spy).run()
    assert spy.checked > 400


# ---- accounting on a hand-checkable world
class _BuyOnce:
    name = "buy_once"

    def __init__(self):
        self.done = False

    def generate(self, ctx):
        if self.done or len(ctx.market.bars("X")) < 21:
            return []
        self.done = True
        return [Signal("X", 1.0, 1.0)]


def test_accounting_on_a_hand_checkable_world(cfg):
    n = 40
    dates = pd.bdate_range("2024-01-01", periods=n)
    opn, close = np.full(n, 100.0), np.full(n, 100.0)
    opn[21], opn[22] = 100.0, 110.0          # buy at day 21's open, sell at day 22's open
    df = pd.DataFrame({"open": opn, "high": opn * 1.01, "low": opn * 0.99, "close": close,
                       "volume": 10_000_000}, index=dates)
    cfg["backtest"].update(start=str(dates[0].date()), mode="delivery", hold_days=1, slippage_bps=0,
                           initial_capital=1_000_000)
    res = BacktestEngine(cfg, {"X": df}, empty_news(), _BuyOnce()).run()

    t = res.trades.iloc[0]
    assert t["shares"] == 500                                   # 5% of 1M = 50k / 100
    assert t["entry_price"] == pytest.approx(100.0) and t["exit_price"] == pytest.approx(110.0)
    assert t["gross_pnl"] == pytest.approx(5_000.0)
    assert t["costs"] > 0 and t["net_pnl"] == pytest.approx(t["gross_pnl"] - t["costs"])
    assert res.equity.iloc[-1] == pytest.approx(1_000_000 + t["net_pnl"])     # cash reconciles to the trade log
    assert len(res.trades) == 1


def test_decision_log_has_reasons(cfg, tmp_path):
    import json
    n = 60
    dates = pd.bdate_range("2024-01-01", periods=n)
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10_000_000}, index=dates)
    cfg["backtest"].update(start=str(dates[0].date()))
    log = tmp_path / "d.jsonl"
    BacktestEngine(cfg, {"X": df}, empty_news(), _BuyOnce(), log).run()
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    assert rows and all("reasons" in r and "evidence" in r for r in rows)