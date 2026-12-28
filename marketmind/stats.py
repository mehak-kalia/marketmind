"""Honest statistics for short, noisy backtests (stdlib + numpy/pandas only)."""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

PERIODS = 252
_N = NormalDist()


def daily_returns(equity: pd.Series, initial_capital: float) -> pd.Series:
    eq = pd.concat([pd.Series([initial_capital], index=[equity.index[0] - pd.Timedelta(days=1)]), equity])
    return eq.pct_change().dropna()


def sharpe(r) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * math.sqrt(PERIODS)) if sd > 0 else float("nan")


def sharpe_ci(r, n_boot: int = 2000, block: int = 5, seed: int = 11, level: float = 0.95):
    """Circular block-bootstrap confidence interval for the annualised Sharpe ratio."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    if n < 30:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block))
    out = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        out[b] = sharpe(r[idx])
    lo, hi = np.nanpercentile(out, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def paired_diff_ci(r1, r2, n_boot: int = 2000, block: int = 5, seed: int = 13):
    """Bootstrap CI for (Sharpe of r1) - (Sharpe of r2), resampling the SAME days for both. Returns (diff, lo, hi)."""
    a, b = np.asarray(r1, dtype=float), np.asarray(r2, dtype=float)
    n = min(len(a), len(b))
    a, b = a[-n:], b[-n:]
    if n < 30:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block))
    d = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        d[i] = sharpe(a[idx]) - sharpe(b[idx])
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return float(sharpe(a) - sharpe(b)), float(lo), float(hi)


def deflated_sharpe(r, n_trials: int, trial_sharpes=None) -> float:
    """Probability that the true Sharpe is > 0 after correcting for having tried `n_trials` variants
    (Bailey & Lopez de Prado, 2014). 0.5 means no better than luck; > 0.95 is the usual bar.

    `trial_sharpes` (annualised Sharpes of the variants tried) sets how spread-out luck could be; if omitted,
    the spread of a single Sharpe estimate is used.
    """
    r = np.asarray(r, dtype=float)
    n = len(r)
    if n < 30 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)                                  # per-period Sharpe
    skew = float(pd.Series(r).skew())
    kurt = float(pd.Series(r).kurt()) + 3.0
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        var = float(np.var(np.asarray(trial_sharpes, dtype=float) / math.sqrt(PERIODS), ddof=1))
    else:
        var = (1 + 0.5 * sr ** 2) / (n - 1)
    k = max(int(n_trials), 1)
    if k == 1:
        sr0 = 0.0
    else:
        g = 0.5772156649
        sr0 = math.sqrt(var) * ((1 - g) * _N.inv_cdf(1 - 1 / k) + g * _N.inv_cdf(1 - 1 / (k * math.e)))
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return float(_N.cdf((sr - sr0) * math.sqrt(n - 1) / denom))


def rank_ic(scores, fwd_returns) -> float:
    """Spearman rank correlation between signal strength and the return that followed."""
    s = pd.Series(np.asarray(scores, dtype=float))
    f = pd.Series(np.asarray(fwd_returns, dtype=float))
    ok = s.notna() & f.notna()
    if ok.sum() < 8 or s[ok].nunique() < 2:
        return float("nan")
    return float(s[ok].rank().corr(f[ok].rank()))
