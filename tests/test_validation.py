import pytest

from marketmind.baselines import REGISTRY
from marketmind.config import load_config
from marketmind.engine import BacktestEngine
from marketmind.pit import PointInTimeNews
from marketmind.strategy import Signal
from marketmind.synthetic import make_synthetic_world


@pytest.fixture()
def cfg():
    c = load_config()
    c["backtest"].update(start="2023-02-01", end=None, hold_days=1, mode="intraday")
    return c


class _Cheater:
    """Reads the RAW news frame (bypassing point-in-time): what a leaky pipeline would look like."""
    name = "cheater"

    def __init__(self, raw):
        self.raw = raw

    def generate(self, ctx):
        day = self.raw[self.raw["published_at"].dt.date == ctx.date.date()]
        return [Signal(symbol=r["symbols"][0], score=0.9 * r["sentiment"], confidence=1.0)
                for _, r in day.iterrows() if r["kind"] == "canary" and r["sentiment"] > 0]


def test_canary_is_effective_and_pit_blocks_it(cfg):
    uni, prices, news_df = make_synthetic_world(alpha=0.0, n_days=300)
    pit = PointInTimeNews(news_df)
    cheat = BacktestEngine(cfg, prices, pit, _Cheater(news_df)).run()
    honest = BacktestEngine(cfg, prices, pit, REGISTRY["naive_sentiment"]()).run()
    assert cheat.metrics["net_pnl"] > 25_000                       # leaked info is clearly profitable
    assert honest.metrics["net_pnl"] <= 0                          # no real edge -> costs win
    assert cheat.metrics["net_pnl"] > honest.metrics["net_pnl"] + 25_000


def test_planted_edge_found_and_null_is_not(cfg):
    res = {}
    for name, alpha in [("planted", 0.006), ("null", 0.0)]:
        uni, prices, news_df = make_synthetic_world(alpha=alpha)
        res[name] = BacktestEngine(cfg, prices, PointInTimeNews(news_df), REGISTRY["naive_sentiment"]()).run()
    assert res["planted"].metrics["gross_pnl"] > 0 > res["null"].metrics["gross_pnl"]
    assert res["planted"].metrics["net_pnl"] > 0
    assert res["null"].metrics["net_pnl"] < 0
    assert res["planted"].metrics["sharpe"] > res["null"].metrics["sharpe"] + 2