"""What the gates did, in numbers: the evidence funnel, and what the rejected items would have earned."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from marketmind.stats import rank_ic

SIGN = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}


def fwd_return(prices: dict, symbol: str, date, h: int):
    """Open-to-open return from the fill day for h trading days: exactly what a delivery trade would earn."""
    df = prices.get(symbol)
    if df is None:
        return None
    i = int(df.index.searchsorted(pd.Timestamp(date)))
    if i + h >= len(df):
        return None
    a, b = float(df["open"].iloc[i]), float(df["open"].iloc[i + h])
    return b / a - 1 if a > 0 else None


def _summ(vals: list) -> dict:
    v = np.array([x for x in vals if x is not None and not math.isnan(x)], dtype=float)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean_bps": None, "se_bps": None, "hit_rate": None}
    se = float(v.std(ddof=1) / math.sqrt(n)) if n > 1 else None
    return {"n": n, "mean_bps": float(v.mean() * 1e4), "se_bps": se * 1e4 if se is not None else None,
            "hit_rate": float((v > 0).mean())}


def dedupe_audit(audit: list) -> list:
    seen, out = set(), []
    for a in audit:
        k = (a["news_id"], a["symbol"])
        if k not in seen:
            seen.add(k)
            out.append(a)
    return out


def gate_counterfactual(audit: list, prices: dict, h: int = 1) -> list:
    """For each gate outcome: how did the stock move in the direction the model predicted?

    A positive number means the model's call was right on average. If the items the gate BLOCKED were as good as
    the ones it let through, the gate is throwing away signal; if they were worse, it is doing its job.
    """
    groups: dict = {}
    for a in dedupe_audit(audit):
        s = SIGN.get(a["direction"], 0.0)
        if s == 0.0:
            continue
        r = fwd_return(prices, a["symbol"], a["date"], h)
        if r is None:
            continue
        groups.setdefault(a["status"], []).append(s * r)
    return [dict(status=k, **_summ(v)) for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))]


def risk_counterfactual(decisions: list, prices: dict, h: int = 1) -> list:
    """For long signals the risk gate saw: what a plain long position would have returned, by gate outcome."""
    groups: dict = {}
    for d in decisions:
        if d.get("score", 0) <= 0:
            continue
        r = fwd_return(prices, d["symbol"], d["date"], h)
        if r is None:
            continue
        reasons = d.get("reasons") or []
        key = "executed" if d.get("executed") else (reasons[0].split("(")[0] if reasons else "blocked")
        groups.setdefault(key, []).append(r)
    return [dict(reason=k, **_summ(v)) for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))]


def event_ic(audit: list, prices: dict, h: int = 1) -> dict:
    """Does the model's directional score line up with what the stock did next? (rank correlation)"""
    s, f = [], []
    for a in dedupe_audit(audit):
        if a["status"] not in ("used", "blocked:quote_not_in_article"):
            continue
        r = fwd_return(prices, a["symbol"], a["date"], h)
        if r is not None:
            s.append(a["item_score"])
            f.append(r)
    return {"n": len(s), "ic": rank_ic(s, f) if s else float("nan")}


def funnel_from_events(events: pd.DataFrame, n_pairs_total: int) -> list:
    """Stages an article-company pair passes before it can become a trade signal."""
    if events.empty:
        return [{"stage": "Tagged pairs", "n": n_pairs_total}]
    main = events[events["subject"] == "main_subject"]
    grounded = main[main["quote_ok"] == 1]
    directional = grounded[grounded["direction"] != "neutral"]
    return [
        {"stage": "Tagged pairs", "n": int(n_pairs_total), "note": "article-company pairs found by the tagger"},
        {"stage": "Read by the model", "n": int(len(events)), "note": "pairs with a stored answer"},
        {"stage": "Company is the subject", "n": int(len(main)), "note": "not a roundup, namesake or passing mention"},
        {"stage": "Quote found in article", "n": int(len(grounded)), "note": "the evidence gate"},
        {"stage": "Clear direction", "n": int(len(directional)), "note": "positive or negative, so it can move a score"},
    ]


def quote_breakdown(events: pd.DataFrame) -> dict:
    n = len(events)
    if n == 0:
        return {"n": 0}
    g, f, e = (int((events["quote_ok"] == v).sum()) for v in (1, 0, -1))
    given = g + f
    return {"n": n, "grounded": g, "fabricated": f, "empty": e,
            "grounding_accuracy": g / given if given else None, "abstention_rate": e / n,
            "fabrication_rate": f / n}
