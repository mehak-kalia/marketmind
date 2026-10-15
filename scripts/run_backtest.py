"""Run one strategy on real data through the same engine used for validation.

  python -m scripts.run_backtest --strategy momentum --hold-days 5
  python -m scripts.run_backtest --strategy naive_sentiment
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from marketmind.baselines import REGISTRY
from marketmind.config import load_config
from marketmind.db import connect
from marketmind.engine import BacktestEngine
from marketmind.pit import PointInTimeNews
from marketmind.prices import load_prices

ap = argparse.ArgumentParser()
ap.add_argument("--strategy", choices=list(REGISTRY), required=True)
ap.add_argument("--start")
ap.add_argument("--end")
ap.add_argument("--mode", choices=["delivery", "intraday"])
ap.add_argument("--hold-days", type=int)
a = ap.parse_args()

cfg = load_config()
for key, val in [("start", a.start), ("end", a.end), ("mode", a.mode), ("hold_days", a.hold_days)]:
    if val is not None:
        cfg["backtest"][key] = val

symbols = pd.read_csv("data/nifty50.csv")["symbol"].tolist()
prices = {}
for s, df in load_prices(symbols).items():
    df = df.dropna(subset=["open", "close"])
    df = df[(df["open"] > 0) & (df["close"] > 0)].sort_index()
    if len(df):
        prices[s] = df
print(f"prices: {len(prices)} symbols, {min(d.index.min() for d in prices.values()).date()} -> "
      f"{max(d.index.max() for d in prices.values()).date()}")

news = PointInTimeNews.from_sqlite(connect())
if len(news):
    span = news.available(pd.Timestamp.now(tz="UTC"))["available_at"]
    n_days = (span.max() - span.min()).days + 1
    print(f"news: {len(news)} articles, available_at {span.min().date()} -> {span.max().date()} ({n_days} days)")
    if a.strategy == "naive_sentiment" and n_days < 60:
        print(f"WARNING: only {n_days} days of news. This run tests the plumbing; it is NOT evidence about the strategy.")
else:
    print("news: none")

strategy = REGISTRY[a.strategy]()
out = Path("results") / f"{strategy.name}_{cfg['backtest']['mode']}_h{cfg['backtest']['hold_days']}"
res = BacktestEngine(cfg, prices, news, strategy, out / "decisions.jsonl").run()

out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"strategy": res.equity, "benchmark": res.benchmark_equity}).to_csv(out / "equity.csv")
res.trades.to_csv(out / "trades.csv", index=False)
(out / "metrics.json").write_text(json.dumps({"strategy": res.metrics, "benchmark": res.benchmark_metrics}, indent=2))

m, b = res.metrics, res.benchmark_metrics
print(f"\n{strategy.name}  |  mode={cfg['backtest']['mode']}  hold_days={cfg['backtest']['hold_days']}  "
      f"{res.equity.index[0].date()} -> {res.equity.index[-1].date()}")
print(f"{'':22s}{'strategy':>12s}{'EW benchmark':>14s}")
for label, key, fmt in [("total return", "total_return", "{:>11.1%}"), ("CAGR", "cagr", "{:>11.1%}"),
                        ("Sharpe", "sharpe", "{:>11.2f}"), ("max drawdown", "max_drawdown", "{:>11.1%}")]:
    print(f"{label:22s}" + fmt.format(m[key]) + " " + fmt.format(b[key]).rjust(13))
print(f"\ntrades={m['n_trades']}  hit_rate={m['hit_rate']:.1%}  avg_exposure={m['avg_exposure']:.1%}")
print(f"gross P&L={m['gross_pnl']:,.0f}  costs={m['total_costs']:,.0f}  net P&L={m['net_pnl']:,.0f}  (INR)")
print(f"saved -> {out}/")