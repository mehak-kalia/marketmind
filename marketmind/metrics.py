from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = 252


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1.0).min())


def compute_metrics(equity, initial_capital, trades=None, rf=0.0, traded_value=0.0, exposure=None) -> dict:
    """`equity` is end-of-day equity indexed by date (post-cost)."""
    eq = pd.concat([pd.Series([initial_capital], index=[equity.index[0] - pd.Timedelta(days=1)]), equity])
    r = eq.pct_change().dropna()
    n = len(r)
    years = max(n / PERIODS, 1e-9)

    total_return = float(eq.iloc[-1] / initial_capital - 1)
    cagr = float((eq.iloc[-1] / initial_capital) ** (1 / years) - 1) if eq.iloc[-1] > 0 else -1.0
    vol = float(r.std(ddof=1) * np.sqrt(PERIODS)) if n > 1 else float("nan")
    excess = r - rf / PERIODS
    sharpe = float(excess.mean() / r.std(ddof=1) * np.sqrt(PERIODS)) if n > 1 and r.std(ddof=1) > 0 else float("nan")
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    sortino = float(excess.mean() / downside * np.sqrt(PERIODS)) if downside > 0 else float("nan")
    mdd = max_drawdown(eq)
    calmar = float(cagr / abs(mdd)) if mdd < 0 else float("nan")

    out = {
        "total_return": total_return, "cagr": cagr, "ann_vol": vol, "sharpe": sharpe, "sortino": sortino,
        "max_drawdown": mdd, "calmar": calmar, "n_days": n,
        "turnover_x_per_year": float(traded_value / eq.mean() / years) if traded_value else 0.0,
        "avg_exposure": float(exposure.mean()) if exposure is not None and len(exposure) else float("nan"),
    }
    if trades is not None and len(trades):
        wins = trades.loc[trades["net_pnl"] > 0, "net_pnl"].sum()
        losses = -trades.loc[trades["net_pnl"] < 0, "net_pnl"].sum()
        out.update({
            "n_trades": int(len(trades)),
            "hit_rate": float((trades["net_pnl"] > 0).mean()),
            "avg_trade_return_net": float(trades["net_return"].mean()),
            "profit_factor": float(wins / losses) if losses > 0 else float("inf"),
            "total_costs": float(trades["costs"].sum()),
            "cost_drag_pct_of_capital": float(trades["costs"].sum() / initial_capital),
            "gross_pnl": float(trades["gross_pnl"].sum()),
            "net_pnl": float(trades["net_pnl"].sum()),
        })
    else:
        out.update({"n_trades": 0, "hit_rate": float("nan"), "avg_trade_return_net": float("nan"),
                    "profit_factor": float("nan"), "total_costs": 0.0, "cost_drag_pct_of_capital": 0.0,
                    "gross_pnl": 0.0, "net_pnl": 0.0})
    return out


def equal_weight_benchmark(prices: dict, dates, initial_capital: float) -> pd.Series:
    """Daily-rebalanced equal-weight buy&hold of the whole universe, close-to-close, no costs."""
    closes = pd.DataFrame({s: df["close"] for s, df in prices.items()}).reindex(dates)
    rets = closes.pct_change().mean(axis=1).fillna(0.0)
    return initial_capital * (1 + rets).cumprod()