from marketmind.baselines import NaiveSentiment
from marketmind.config import load_config
from marketmind.engine import BacktestEngine
from marketmind.pit import PointInTimeNews
from marketmind.strategy import Signal
from marketmind.synthetic import make_synthetic_world


class Cheater:
    """Peeks at articles published AFTER the decision time. A leaky pipeline would behave like this."""
    name = "cheater"

    def __init__(self, raw):
        self.raw = raw

    def generate(self, ctx):
        day = self.raw[self.raw["published_at"].dt.date == ctx.date.date()]
        return [Signal(symbol=r["symbols"][0], score=0.9 * r["sentiment"], confidence=1.0)
                for _, r in day.iterrows() if r["kind"] == "canary" and r["sentiment"] > 0]


cfg = load_config()
cfg["backtest"].update(start="2023-02-01", end=None, hold_days=1, mode="intraday")

print(f"{'world / strategy':38s} {'gross P&L':>11s} {'net P&L':>11s} {'Sharpe':>7s} {'trades':>7s}")
rows = []
for label, alpha in [("PLANTED edge (alpha=0.6%)", 0.006), ("NULL world (alpha=0)", 0.0)]:
    uni, prices, news_df = make_synthetic_world(alpha=alpha)
    pit = PointInTimeNews(news_df)
    rows.append((f"{label} / honest", BacktestEngine(cfg, prices, pit, NaiveSentiment()).run()))
    if alpha == 0.0:
        rows.append((f"{label} / CHEATER (leak)", BacktestEngine(cfg, prices, pit, Cheater(news_df)).run()))

for name, r in rows:
    m = r.metrics
    print(f"{name:38s} {m['gross_pnl']:>11,.0f} {m['net_pnl']:>11,.0f} {m['sharpe']:>7.2f} {m['n_trades']:>7d}")

print("\nExpected: planted -> clearly positive; null -> gross near 0, net negative (costs);")
print("cheater -> big profit only because it breaks the rules.")