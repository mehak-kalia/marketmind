from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from marketmind.costs import CostModel
from marketmind.metrics import compute_metrics, equal_weight_benchmark
from marketmind.pit import PointInTimeNews
from marketmind.risk import PortfolioState, RiskGate
from marketmind.strategy import DecisionContext, MarketView
from marketmind.timeutil import decision_ts


@dataclass
class BacktestResult:
    strategy: str
    equity: pd.Series
    exposure: pd.Series
    trades: pd.DataFrame
    decisions: list
    metrics: dict
    benchmark_equity: pd.Series
    benchmark_metrics: dict
    config: dict = field(default_factory=dict)


class BacktestEngine:
    def __init__(self, cfg: dict, prices: dict, news: PointInTimeNews, strategy, decision_log_path=None):
        self.cfg = cfg
        self.prices = prices
        self.news = news
        self.strategy = strategy
        self.bt = cfg["backtest"]
        self.costs = CostModel.from_config(cfg)
        self.gate = RiskGate(cfg["risk"])
        self.slip = self.bt["slippage_bps"] / 10_000.0
        self.mode = self.bt["mode"]
        if self.mode not in ("delivery", "intraday"):
            raise ValueError("backtest.mode must be 'delivery' or 'intraday'")
        self.log_path = Path(decision_log_path) if decision_log_path else None

    def _dates(self) -> pd.DatetimeIndex:
        idx = pd.DatetimeIndex(sorted(set().union(*[set(df.index) for df in self.prices.values()])))
        lo = pd.Timestamp(self.bt["start"]) if self.bt.get("start") else idx[0]
        hi = pd.Timestamp(self.bt["end"]) if self.bt.get("end") else idx[-1]
        return idx[(idx >= lo) & (idx <= hi)]

    @staticmethod
    def _vol_adv(view: MarketView, sym: str):
        b = view.bars(sym, 21)
        if len(b) < 21:
            return None, None
        r = b["close"].pct_change().dropna()
        vol = float(r.std(ddof=1) * math.sqrt(252))
        adv = float((b["close"] * b["volume"]).iloc[-20:].mean())
        return vol, adv

    def _sell(self, sym, pos, price_raw, date, reason, trades, cash):
        px = price_raw * (1 - self.slip)
        value = pos["shares"] * px
        fees = self.costs.compute("sell", value, self.mode)["total"]
        cash += value - fees
        total_costs = pos["entry_costs"] + fees
        gross = (px - pos["entry_price"]) * pos["shares"]
        net = gross - total_costs
        trades.append({
            "symbol": sym, "entry_date": pos["entry_date"], "exit_date": date, "shares": pos["shares"],
            "entry_price": pos["entry_price"], "exit_price": px, "gross_pnl": gross, "costs": total_costs,
            "net_pnl": net, "net_return": net / (pos["entry_price"] * pos["shares"]), "exit_reason": reason,
            "score": pos["score"], "confidence": pos["confidence"],
            "evidence": json.dumps(pos["evidence"], default=str),
        })
        return cash, value

    def run(self) -> BacktestResult:
        dates = self._dates()
        cash = float(self.bt["initial_capital"])
        positions: dict = {}
        last_close: dict = {}
        trades: list = []
        decisions: list = []
        eq_rows, exp_rows = [], []
        peak = cash
        traded_value = 0.0
        universe = list(self.prices)
        lookback = self.cfg["news"]["lookback_hours"]

        for i, t in enumerate(dates):
            # 1) delivery exits at the open
            if self.mode == "delivery":
                for sym in list(positions):
                    pos = positions[sym]
                    if i - pos["entry_idx"] >= self.bt["hold_days"] and t in self.prices[sym].index:
                        cash, val = self._sell(sym, pos, float(self.prices[sym].at[t, "open"]), t,
                                               "hold_period", trades, cash)
                        traded_value += val
                        del positions[sym]

            # 2) decision: the strategy only ever sees bars < t and news available at 09:00 IST
            equity_pre = cash + sum(p["shares"] * last_close.get(s, p["entry_price"]) for s, p in positions.items())
            view = MarketView(self.prices, t)
            ctx = DecisionContext(date=t, decision_ts=decision_ts(t, self.cfg), market=view, news=self.news,
                                  universe=universe, held=set(positions), lookback_hours=lookback)
            signals = sorted(self.strategy.generate(ctx), key=lambda s: abs(s.score) * s.confidence, reverse=True)

            # 3) risk gate, then fill at today's open
            new_today = 0
            for sig in signals:
                if sig.symbol not in self.prices:
                    continue
                gross_value = sum(p["shares"] * last_close.get(s, p["entry_price"]) for s, p in positions.items())
                state = PortfolioState(equity=equity_pre, cash=cash, gross_value=gross_value,
                                       n_positions=len(positions), held=set(positions),
                                       new_trades_today=new_today, peak_equity=peak)
                vol, adv = self._vol_adv(view, sig.symbol)
                gate = self.gate.check(sig, state, vol, adv)
                rec = {"date": str(t.date()), "symbol": sig.symbol, "score": sig.score, "confidence": sig.confidence,
                       "allowed": gate.allowed, "reasons": list(gate.reasons), "notional_target": gate.notional,
                       "evidence": sig.evidence, "meta": sig.meta, "executed": False}

                if gate.allowed:
                    if t not in self.prices[sig.symbol].index:
                        rec["allowed"], rec["reasons"] = False, ["blocked:no_bar"]
                    else:
                        px = float(self.prices[sig.symbol].at[t, "open"]) * (1 + self.slip)
                        shares = int(min(gate.notional, cash / 1.004) // px)   # headroom for fees
                        while shares > 0:
                            val = shares * px
                            fees = self.costs.compute("buy", val, self.mode)["total"]
                            if val + fees <= cash:
                                break
                            shares -= 1
                        if shares < 1:
                            rec["allowed"], rec["reasons"] = False, rec["reasons"] + ["blocked:cannot_afford_1_share"]
                        else:
                            cash -= val + fees
                            traded_value += val
                            positions[sig.symbol] = {
                                "shares": shares, "entry_idx": i, "entry_date": t, "entry_price": px,
                                "entry_costs": fees, "score": sig.score, "confidence": sig.confidence,
                                "evidence": sig.evidence,
                            }
                            new_today += 1
                            rec.update(executed=True, shares=shares, fill_price=px)
                decisions.append(rec)

            # 4) intraday: flatten at the close
            if self.mode == "intraday":
                for sym in list(positions):
                    if positions[sym]["entry_idx"] == i:
                        cash, val = self._sell(sym, positions[sym], float(self.prices[sym].at[t, "close"]), t,
                                               "intraday_close", trades, cash)
                        traded_value += val
                        del positions[sym]

            # 5) mark to market at the close
            for sym, df in self.prices.items():
                if t in df.index:
                    last_close[sym] = float(df.at[t, "close"])
            holdings = sum(p["shares"] * last_close.get(s, p["entry_price"]) for s, p in positions.items())
            equity = cash + holdings
            peak = max(peak, equity)
            eq_rows.append((t, equity))
            exp_rows.append((t, holdings / equity if equity else 0.0))

        # liquidate leftovers at the final close so trade stats are complete
        if positions:
            t = dates[-1]
            for sym in list(positions):
                px_raw = last_close.get(sym, positions[sym]["entry_price"])
                cash, val = self._sell(sym, positions[sym], px_raw, t, "end_of_backtest", trades, cash)
                traded_value += val
                del positions[sym]
            eq_rows[-1] = (t, cash)

        equity_s = pd.Series({d: v for d, v in eq_rows}).sort_index()
        exposure_s = pd.Series({d: v for d, v in exp_rows}).sort_index()
        trades_df = pd.DataFrame(trades)
        init = float(self.bt["initial_capital"])
        metrics = compute_metrics(equity_s, init, trades_df, rf=self.bt["risk_free_rate"],
                                  traded_value=traded_value, exposure=exposure_s)
        bench = equal_weight_benchmark(self.prices, dates, init)
        bench_metrics = compute_metrics(bench, init, None, rf=self.bt["risk_free_rate"])

        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "w") as f:
                for r in decisions:
                    f.write(json.dumps(r, default=str) + "\n")

        return BacktestResult(self.strategy.name, equity_s, exposure_s, trades_df, decisions, metrics, bench,
                              bench_metrics, {"backtest": self.bt, "risk": self.cfg["risk"], "costs": self.cfg["costs"]})