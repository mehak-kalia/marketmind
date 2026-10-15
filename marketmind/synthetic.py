"""Synthetic market + news world for pipeline validation.

PLANTED world: news sentiment genuinely predicts the next open->close move (alpha > 0).
NULL world   : identical but alpha = 0. A working pipeline must NOT find an edge there.
LEAK CANARY  : articles published AFTER the decision time (11:00 IST) whose sentiment mirrors that same
               day's realised move. If any code path leaks the future, the canary makes results look
               spectacular, so spectacular results here mean a bug.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from marketmind.timeutil import ist_to_utc

POS_TEMPLATES = [
    "{n} shares surge after strong quarterly results",
    "{n} jumps on record order win and upgrade",
    "{n} rallies as profit beats estimates",
]
NEG_TEMPLATES = [
    "{n} shares plunge on weak guidance and downgrade",
    "{n} slumps after regulator probe and penalty",
    "{n} falls as profit misses estimates",
]


def make_synthetic_world(n_symbols: int = 20, n_days: int = 400, seed: int = 7, alpha: float = 0.006,
                         news_prob: float = 0.12, canary_prob: float = 0.05, start: str = "2023-01-02"):
    """Returns (universe_df, prices_by_symbol, news_df)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    symbols = [f"SYN{i:02d}" for i in range(n_symbols)]
    universe = pd.DataFrame({"symbol": symbols, "name": [f"Synth Corp {i:02d}" for i in range(n_symbols)]})

    # Demean the market factor so the benchmark isn't dominated by one seed's lucky or unlucky draw.
    mkt_gap = rng.normal(0, 0.003, n_days)
    mkt_gap -= mkt_gap.mean()
    mkt_intra = rng.normal(0, 0.007, n_days)
    mkt_intra = mkt_intra - mkt_intra.mean() + 0.0003

    prices = {}
    news_rows = []

    for si, sym in enumerate(symbols):
        beta = rng.uniform(0.7, 1.3)
        gap = beta * mkt_gap + rng.normal(0, 0.004, n_days)
        intra = beta * mkt_intra + rng.normal(0, 0.010, n_days)

        for di, d in enumerate(dates):
            # Legit news: published between prev-day 16:00 IST and 08:30 IST on day d -> usable at 09:00.
            if rng.random() < news_prob:
                s = rng.choice([-1, 1])
                intra[di] += alpha * s
                prev = d - pd.tseries.offsets.BDay(1)
                start_local = pd.Timestamp(prev.date()) + pd.Timedelta(hours=16)
                end_local = pd.Timestamp(d.date()) + pd.Timedelta(hours=8, minutes=30)
                pub_local = start_local + (end_local - start_local) * rng.random()
                tpl = rng.choice(POS_TEMPLATES if s > 0 else NEG_TEMPLATES)
                pub = ist_to_utc(pub_local)
                news_rows.append({
                    "id": f"{sym}-{di}-n", "source": "synthetic", "title": tpl.format(n=f"SynthCo{si:02d}"),
                    "summary": "", "published_at": pub, "available_at": pub + pd.Timedelta(minutes=5),
                    "symbols": [sym], "kind": "legit", "sentiment": int(s),
                })
            # Leak canary: published 11:00 IST on day d (AFTER the decision time), mirrors that day's move.
            if rng.random() < canary_prob:
                s = 1 if intra[di] > 0 else -1
                pub = ist_to_utc(pd.Timestamp(d.date()) + pd.Timedelta(hours=11))
                tpl = rng.choice(POS_TEMPLATES if s > 0 else NEG_TEMPLATES)
                news_rows.append({
                    "id": f"{sym}-{di}-c", "source": "synthetic", "title": tpl.format(n=f"SynthCo{si:02d}"),
                    "summary": "", "published_at": pub, "available_at": pub + pd.Timedelta(minutes=5),
                    "symbols": [sym], "kind": "canary", "sentiment": int(s),
                })

        close = np.empty(n_days)
        opn = np.empty(n_days)
        prev_close = 100.0 * rng.uniform(0.5, 4.0)
        for di in range(n_days):
            opn[di] = prev_close * (1 + gap[di])
            close[di] = opn[di] * (1 + intra[di])
            prev_close = close[di]
        hi = np.maximum(opn, close) * 1.002
        lo = np.minimum(opn, close) * 0.998
        vol = rng.integers(2_000_000, 8_000_000, n_days)
        df = pd.DataFrame({"open": opn, "high": hi, "low": lo, "close": close, "volume": vol}, index=dates)
        df.index.name = "date"
        prices[sym] = df

    return universe, prices, pd.DataFrame(news_rows)