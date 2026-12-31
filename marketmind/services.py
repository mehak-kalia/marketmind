"""Everything the web app does, as plain functions (so scripts and tests can call them too).

Two "worlds" share the same code:
  real  your prices in data/prices and your news in data/marketmind.db
  demo  synthetic prices and news generated on the fly, kept apart in demo_data/ and results_demo/
"""
from __future__ import annotations

import copy
import json
import math
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from marketmind import events as ev
from marketmind.agent import EVENT_KINDS, build_event_strategy
from marketmind.analysis import (event_ic, funnel_from_events, gate_counterfactual, quote_breakdown,
                                 risk_counterfactual)
from marketmind.baselines import REGISTRY, lexicon_score
from marketmind.config import ROOT, load_config
from marketmind.db import connect
from marketmind.engine import BacktestEngine
from marketmind.pit import PointInTimeNews
from marketmind.quant import HybridNewsPrice, describe, row_for, trend_score
from marketmind.risk import PortfolioState, RiskGate
from marketmind.stats import daily_returns, deflated_sharpe, paired_diff_ci, sharpe, sharpe_ci
from marketmind.strategy import DecisionContext, MarketView
from marketmind.synthetic import make_synthetic_world
from marketmind.timeutil import decision_ts

BASELINES = {"naive_sentiment": "Naive sentiment (word list)", "momentum": "Momentum, 20 days"}
STRATEGY_LABELS = {
    "hybrid_news_price": "News + price blend (verified news, confirmed by price trend)",
    "grounded_agent": "Grounded agent (quote must be in the article)",
    "ungrounded_llm": "Ungrounded LLM (quote never checked)",
    "entity_swap_control": "Control: events attached to the wrong company",
    **BASELINES,
    "price_trend": "Price trend (volatility-adjusted 20/60-day momentum)",
    "sma_cross": "Moving-average cross (20 over 50-day average)",
    "ema_cross": "Exponential average cross (20 over 50)",
    "macd": "MACD (trend from two exponential averages)",
    "breakout_55": "New high breakout (above the last 55 days)",
    "rsi_reversion": "RSI oversold bounce (in a rising stock)",
    "bollinger_reversion": "Bollinger reversion (far below the 20-day average)",
    "momentum_rotation": "Momentum rotation (strongest 90-day performers)",
}
MODEL_STRATEGIES = list(EVENT_KINDS) + ["hybrid_news_price"]
PRICE_STRATEGIES = ["price_trend", "sma_cross", "ema_cross", "macd", "breakout_55", "rsi_reversion",
                    "bollinger_reversion", "momentum_rotation"]
DEMO_MODEL = ev.RULE_MODEL

# Thresholds used by the hypothesis tracker. Change them here, before looking at results.
H_THRESHOLDS = {"grounded_share": 0.90, "min_pairs": 100, "dsr": 0.95}

_lock = threading.RLock()


# ------------------------------------------------------------------------------------------------- worlds
class World:
    def __init__(self, name: str):
        self.name = name
        self.cfg = load_config()
        if name == "demo":
            self.results_dir = ROOT / "results_demo"
            self.db_path = ROOT / "demo_data" / "demo.db"
            self._build_demo()
        else:
            self.results_dir = ROOT / "results"
            self.db_path = ROOT / "data" / "marketmind.db"
            self._load_real()
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.load_news()

    # real ---------------------------------------------------------------------------------------------
    def _load_real(self):
        uni_path = ROOT / "data" / "nifty50.csv"
        self.universe = pd.read_csv(uni_path) if uni_path.exists() else pd.DataFrame(columns=["symbol", "name"])
        PRICES_DIR = Path("data/prices")                              # same folder fetch_prices writes to
        self.prices = {}
        for s in self.universe["symbol"]:
            p = ROOT / PRICES_DIR / f"{s}.csv"
            if p.exists():
                df = pd.read_csv(p, index_col="date", parse_dates=True).dropna(subset=["open", "close"])
                df = df[(df["open"] > 0) & (df["close"] > 0)].sort_index()
                if len(df):
                    self.prices[s] = df

    # demo ---------------------------------------------------------------------------------------------
    def _build_demo(self):
        uni, prices, news = make_synthetic_world(n_symbols=20, n_days=420, seed=7, alpha=0.006, news_prob=0.12,
                                                 canary_prob=0.0, start="2025-01-01")
        uni = uni.assign(name=[f"SynthCo{i:02d}" for i in range(len(uni))], sector="Synthetic")
        self.universe, self.prices = uni, prices
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not self.db_path.exists()
        conn = connect(self.db_path)
        if fresh or conn.execute("SELECT COUNT(*) FROM news").fetchone()[0] == 0:
            rows = [(r.id, r.source, r.title, r.summary, "", r.published_at.isoformat(), r.available_at.isoformat(),
                     r.available_at.isoformat()) for r in news.itertuples()]
            conn.executemany("INSERT OR IGNORE INTO news (id, source, title, summary, url, published_at, fetched_at,"
                             " available_at) VALUES (?,?,?,?,?,?,?,?)", rows)
            conn.executemany("INSERT OR IGNORE INTO news_entities (news_id, symbol) VALUES (?,?)",
                             [(r.id, s) for r in news.itertuples() for s in r.symbols])
            conn.commit()
        conn.close()

    # shared -------------------------------------------------------------------------------------------
    def conn(self) -> sqlite3.Connection:
        c = connect(self.db_path)
        ev._ensure_schema(c)
        return c

    def load_news(self):
        c = self.conn()
        self.news = PointInTimeNews.from_sqlite(c)
        c.close()

    @property
    def names(self) -> dict:
        return dict(zip(self.universe["symbol"], self.universe["name"])) if len(self.universe) else {}


_worlds: dict = {}


def get_world(name: str = "real", reload: bool = False) -> World:
    if reload:
        _OUTLOOK_CACHE.clear()
    name = "demo" if name == "demo" else "real"
    with _lock:
        if reload or name not in _worlds:
            _worlds[name] = World(name)
        return _worlds[name]


def _clean(o):
    """Make a structure JSON-safe: NaN/inf -> None, numpy and pandas scalars -> python."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return o


# ------------------------------------------------------------------------------------------------- status
def ollama_models(timeout: float = 1.5) -> dict:
    """Which local models Ollama has. Never raises: the app must work without Ollama."""
    out: dict = {"running": False, "models": [], "error": None}

    def probe():
        try:
            import ollama
            lst = ollama.list()
            items = getattr(lst, "models", None) or lst.get("models", [])
            names = []
            for m in items:
                names.append(getattr(m, "model", None) or m.get("model") or m.get("name"))
            out.update(running=True, models=sorted(n for n in names if n))
        except Exception as ex:                                      # not installed, not running, ...
            out["error"] = f"{type(ex).__name__}: {str(ex)[:120]}"

    t = threading.Thread(target=probe, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive() and not out["error"]:
        out["error"] = "Ollama did not answer in time"
    import os
    if os.environ.get("MM_LLM_API_KEY"):                              # a hosted model counts as available too
        out["models"] = out["models"] + ["api:" + os.environ.get("MM_LLM_MODEL", "gemini-3.1-flash-lite")]
        out["running"] = True
    return out


def status(world: str = "real") -> dict:
    w = get_world(world)
    today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
    px_first = min((d.index.min() for d in w.prices.values()), default=None)
    px_last = max((d.index.max() for d in w.prices.values()), default=None)
    c = w.conn()
    n_news = c.execute("SELECT COUNT(*) FROM news").fetchone()[0]
    span = c.execute("SELECT MIN(available_at), MAX(available_at) FROM news").fetchone()
    n_tagged = c.execute("SELECT COUNT(DISTINCT news_id) FROM news_entities").fetchone()[0]
    n_pairs = c.execute("SELECT COUNT(*) FROM news_entities").fetchone()[0]
    per_day = pd.read_sql_query(
        "SELECT substr(available_at,1,10) AS day, COUNT(*) AS n FROM news GROUP BY day ORDER BY day", c)
    per_source = pd.read_sql_query("SELECT source, COUNT(*) AS n FROM news GROUP BY source ORDER BY n DESC LIMIT 12", c)
    models = pd.read_sql_query(
        "SELECT model, prompt_hash, COUNT(*) AS n, SUM(quote_ok=1) AS grounded, SUM(quote_ok=0) AS fabricated,"
        " SUM(quote_ok=-1) AS empty, MAX(created_at) AS last FROM llm_events GROUP BY model, prompt_hash "
        "ORDER BY n DESC", c)
    c.close()

    news_days = set(per_day["day"]) if len(per_day) else set()
    overlap = 0
    if px_last is not None and news_days:
        overlap = sum(1 for d in news_days if d >= str(px_first.date()) and d <= str(px_last.date()))
    stale_days = int((today - px_last).days) if px_last is not None else None
    notes = []
    if world == "real":
        if not w.prices:
            notes.append({"level": "bad", "text": "No price files found. Run: python -m scripts.fetch_prices"})
        elif stale_days is not None and stale_days > 4:
            notes.append({"level": "warn", "text": f"Prices end {px_last.date()} ({stale_days} days ago). "
                                                   "Run: python -m scripts.fetch_prices"})
        if n_news == 0:
            notes.append({"level": "bad", "text": "No news in the database. Run: python -m scripts.import_news"})
        elif overlap < 20:
            notes.append({"level": "warn", "text": f"News and prices overlap on only {overlap} day(s). A news "
                                                   "backtest needs weeks of overlap: refresh both."})
        if models.empty:
            notes.append({"level": "warn", "text": "No model answers stored yet. Open Extraction to read articles."})
    return _clean({
        "world": world,
        "prices": {"symbols": len(w.prices), "first": px_first, "last": px_last, "stale_days": stale_days,
                   "bars": int(sum(len(d) for d in w.prices.values()))},
        "news": {"articles": n_news, "tagged_articles": n_tagged, "pairs": n_pairs,
                 "first": span[0], "last": span[1], "overlap_days": overlap,
                 "per_day": per_day.tail(45).to_dict("records"), "per_source": per_source.to_dict("records")},
        "models": models.to_dict("records"),
        "notes": notes, "ollama": ollama_models(),
        "config": {"start": w.cfg["backtest"]["start"], "mode": w.cfg["backtest"]["mode"],
                   "hold_days": w.cfg["backtest"]["hold_days"], "capital": w.cfg["backtest"]["initial_capital"]},
    })


# ------------------------------------------------------------------------------------------------ backtests
def _events_for(w: World, model: str) -> pd.DataFrame:
    c = w.conn()
    df = ev.load_events(c, model)
    c.close()
    return df


def make_strategy(w: World, strategy: str, model: str):
    if strategy in REGISTRY:
        return REGISTRY[strategy]()
    if strategy == "hybrid_news_price":
        return HybridNewsPrice(build_event_strategy("grounded_agent", _events_for(w, model), model))
    if strategy in EVENT_KINDS:
        return build_event_strategy(strategy, _events_for(w, model), model)
    raise ValueError(f"unknown strategy: {strategy}")


def apply_overrides(cfg: dict, o: Optional[dict]) -> dict:
    cfg = copy.deepcopy(cfg)
    for k, v in (o or {}).items():
        if v in (None, ""):
            continue
        if k in ("start", "end", "mode", "hold_days", "slippage_bps", "initial_capital"):
            cfg["backtest"][k] = v
        elif k.startswith("risk."):
            cfg["risk"][k[5:]] = v
    bt = cfg["backtest"]
    bt["hold_days"], bt["slippage_bps"] = int(bt["hold_days"]), float(bt["slippage_bps"])
    bt["initial_capital"] = float(bt["initial_capital"])
    for k, v in list(cfg["risk"].items()):
        if isinstance(v, (int, float)):
            cfg["risk"][k] = type(v)(v)
    return cfg


def run_backtest(world: str, strategy: str, model: str = ev.MODEL, overrides: Optional[dict] = None,
                 label: str = "") -> dict:
    w = get_world(world)
    if not w.prices:
        raise ValueError("No prices loaded for this data set.")
    strat = make_strategy(w, strategy, model)
    overrides = dict(overrides or {})
    if "hold_days" not in overrides and getattr(strat, "default_hold", None):
        overrides["hold_days"] = strat.default_hold                # each rule has the holding period it was designed for
    cfg = apply_overrides(w.cfg, overrides)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_id = f"{strategy}_{cfg['backtest']['mode']}_h{cfg['backtest']['hold_days']}_{stamp}"
    out = w.results_dir / run_id
    prices = {s: d for s, d in w.prices.items()}
    res = BacktestEngine(cfg, prices, w.news, strat, out / "decisions.jsonl").run()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"strategy": res.equity, "benchmark": res.benchmark_equity}).to_csv(out / "equity.csv")
    res.trades.to_csv(out / "trades.csv", index=False)
    audit = getattr(strat, "audit", [])
    with open(out / "gate_audit.jsonl", "w") as f:
        for a in audit:
            f.write(json.dumps(a, default=str) + "\n")
    meta = {"run_id": run_id, "strategy": strategy, "strategy_name": strat.name, "model": model if strategy in MODEL_STRATEGIES else None,
            "label": label, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "world": world,
            "overrides": overrides or {}, "counts": dict(getattr(strat, "counts", {})),
            "mode": cfg["backtest"]["mode"], "hold_days": cfg["backtest"]["hold_days"],
            "start": str(res.equity.index[0].date()), "end": str(res.equity.index[-1].date())}
    (out / "metrics.json").write_text(json.dumps({"strategy": res.metrics, "benchmark": res.benchmark_metrics,
                                                  "meta": meta}, indent=2, default=str))
    return get_run(world, run_id)


def _run_dirs(w: World):
    return sorted([p for p in w.results_dir.iterdir() if (p / "metrics.json").exists()],
                  key=lambda p: (p / "metrics.json").stat().st_mtime, reverse=True)


def _run_summary(p: Path) -> dict:
    m = json.loads((p / "metrics.json").read_text())
    meta = m.get("meta") or {"run_id": p.name, "strategy": p.name.split("_")[0], "strategy_name": p.name,
                              "legacy": True, "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))}
    meta.setdefault("run_id", p.name)
    s, b = m["strategy"], m["benchmark"]
    return {**meta, "metrics": s, "benchmark": b}


def list_runs(world: str = "real") -> list:
    w = get_world(world)
    return _clean([_run_summary(p) for p in _run_dirs(w)])


def _read_run(w: World, run_id: str):
    p = w.results_dir / re.sub(r"[^\w.\-@]", "", run_id)
    if not (p / "metrics.json").exists():
        raise FileNotFoundError(run_id)
    eq = pd.read_csv(p / "equity.csv", index_col=0, parse_dates=True)
    return p, eq


def get_run(world: str, run_id: str, horizon: int = 1) -> dict:
    w = get_world(world)
    p, eq = _read_run(w, run_id)
    summ = _run_summary(p)
    init = float(summ["metrics"].get("initial_capital") or w.cfg["backtest"]["initial_capital"])
    init = float(eq["strategy"].iloc[0]) if False else init
    r = daily_returns(eq["strategy"], w.cfg["backtest"]["initial_capital"])
    lo, hi = sharpe_ci(r)
    n_trials = max(1, len([x for x in list_runs(world) if x.get("strategy") == summ.get("strategy")]))
    dsr = deflated_sharpe(r, n_trials=max(1, len(_run_dirs(w))))
    trades = pd.read_csv(p / "trades.csv") if (p / "trades.csv").exists() and (p / "trades.csv").stat().st_size > 5 else pd.DataFrame()
    decisions = []
    if (p / "decisions.jsonl").exists():
        decisions = [json.loads(l) for l in (p / "decisions.jsonl").read_text().splitlines() if l.strip()]
    audit = []
    if (p / "gate_audit.jsonl").exists():
        audit = [json.loads(l) for l in (p / "gate_audit.jsonl").read_text().splitlines() if l.strip()]
    reasons: dict = {}
    for d in decisions:
        for rs in (d.get("reasons") or []):
            k = rs.split("(")[0]
            reasons[k] = reasons.get(k, 0) + 1
    step = max(1, len(eq) // 400)
    eqs = eq.iloc[::step]
    if eqs.index[-1] != eq.index[-1]:
        eqs = pd.concat([eqs, eq.iloc[[-1]]])
    dd = (eq["strategy"] / eq["strategy"].cummax() - 1)
    return _clean({
        **summ,
        "equity": {"dates": [d.strftime("%Y-%m-%d") for d in eqs.index], "strategy": eqs["strategy"].round(2).tolist(),
                   "benchmark": eqs["benchmark"].round(2).tolist(),
                   "drawdown": dd.iloc[::step].round(5).tolist()},
        "stats": {"sharpe": sharpe(r), "sharpe_ci": [lo, hi], "n_days": int(len(r)), "deflated_sharpe": dsr,
                  "n_trials": int(len(_run_dirs(w)))},
        "decision_counts": {"signals": len(decisions), "executed": sum(1 for d in decisions if d.get("executed")),
                            "blocked": sum(1 for d in decisions if not d.get("allowed")), "reasons": reasons},
        "trades": trades.tail(200).to_dict("records") if len(trades) else [],
        "trade_count": int(len(trades)),
        "audit_available": bool(audit),
    })


def run_audit(world: str, run_id: str, horizon: int = 1) -> dict:
    """The gates, in numbers: what each stage let through and what the stock did next."""
    w = get_world(world)
    p, _ = _read_run(w, run_id)
    audit = [json.loads(l) for l in (p / "gate_audit.jsonl").read_text().splitlines() if l.strip()] \
        if (p / "gate_audit.jsonl").exists() else []
    decisions = [json.loads(l) for l in (p / "decisions.jsonl").read_text().splitlines() if l.strip()] \
        if (p / "decisions.jsonl").exists() else []
    status_counts: dict = {}
    for a in audit:
        status_counts[a["status"]] = status_counts.get(a["status"], 0) + 1
    return _clean({
        "run_id": run_id, "horizon": horizon, "n_audit": len(audit), "status_counts": status_counts,
        "evidence_gate": gate_counterfactual(audit, w.prices, horizon) if audit else [],
        "risk_gate": risk_counterfactual(decisions, w.prices, horizon),
        "ic": event_ic(audit, w.prices, horizon) if audit else None,
        "examples": {k: [a for a in audit if a["status"] == k][:6]
                     for k in ("blocked:quote_not_in_article", "abstain:no_quote")},
    })


def compare_runs(world: str, ids: list) -> dict:
    w = get_world(world)
    out, series, rets = [], {}, {}
    for rid in ids[:6]:
        p, eq = _read_run(w, rid)
        s = _run_summary(p)
        norm = eq["strategy"] / eq["strategy"].iloc[0]
        series[rid] = norm
        rets[rid] = daily_returns(eq["strategy"], w.cfg["backtest"]["initial_capital"])
        out.append(s)
    bench = None
    if ids:
        _, eq0 = _read_run(w, ids[0])
        bench = eq0["benchmark"] / eq0["benchmark"].iloc[0]
    idx = sorted(set().union(*[set(s.index) for s in series.values()])) if series else []
    df = pd.DataFrame(series).reindex(idx).ffill()
    diff = None
    if len(ids) >= 2:
        d, lo, hi = paired_diff_ci(rets[ids[0]].values, rets[ids[1]].values)
        diff = {"a": ids[0], "b": ids[1], "sharpe_diff": d, "ci": [lo, hi]}
    return _clean({
        "runs": out, "dates": [d.strftime("%Y-%m-%d") for d in idx],
        "series": {k: df[k].round(4).tolist() for k in df.columns},
        "benchmark": bench.reindex(idx).ffill().round(4).tolist() if bench is not None else None,
        "paired": diff})


def delete_run(world: str, run_id: str) -> bool:
    import shutil
    w = get_world(world)
    p, _ = _read_run(w, run_id)
    shutil.rmtree(p)
    return True


# ------------------------------------------------------------------------------------------------- news
def _clip(s, n=240):
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[:n - 1] + "…"


def news_page(world: str, model: str, q: str = "", symbol: str = "", gate: str = "all", offset: int = 0,
              limit: int = 30) -> dict:
    """Articles with the model's answer for each tagged company, newest first."""
    w = get_world(world)
    c = w.conn()
    where, args = ["1=1"], [model, ev.prompt_hash_for(model)]
    if q:
        where.append("(n.title LIKE ? OR n.summary LIKE ?)")
        args += [f"%{q}%", f"%{q}%"]
    if symbol:
        where.append("e.symbol = ?")
        args.append(symbol)
    gate_sql = {"grounded": "l.quote_ok = 1", "fabricated": "l.quote_ok = 0", "empty": "l.quote_ok = -1",
                "unread": "l.news_id IS NULL", "read": "l.news_id IS NOT NULL"}.get(gate)
    if gate_sql:
        where.append(gate_sql)
    base = (" FROM news n JOIN news_entities e ON e.news_id = n.id LEFT JOIN llm_events l ON l.news_id = n.id "
            "AND l.symbol = e.symbol AND l.model = ? AND l.prompt_hash = ? WHERE " + " AND ".join(where))
    total = c.execute("SELECT COUNT(*)" + base, args).fetchone()[0]
    rows = c.execute(
        "SELECT n.id, e.symbol, n.title, n.summary, n.source, n.available_at, l.subject, l.event_type, l.direction,"
        " l.magnitude, l.evidence_quote, l.quote_ok" + base + " ORDER BY n.available_at DESC LIMIT ? OFFSET ?",
        args + [limit, offset]).fetchall()
    c.close()
    items = []
    for r in rows:
        text = ev.article_text(r[2], r[3])
        items.append({"id": r[0], "symbol": r[1], "company": w.names.get(r[1], r[1]), "title": r[2],
                      "text": _clip(text, 420), "source": r[4], "available_at": r[5],
                      "event": None if r[6] is None else {
                          "subject": r[6], "event_type": r[7], "direction": r[8], "magnitude": r[9],
                          "quote": r[10], "quote_ok": r[11]}})
    return _clean({"total": total, "items": items, "offset": offset})


# ------------------------------------------------------------------------------------------- extraction
class ExtractionJob:
    def __init__(self, world, model, limit, sleep, since, symbols):
        self.id = uuid.uuid4().hex[:8]
        self.world, self.model, self.limit, self.sleep = world, model, limit, sleep
        self.since, self.symbols = since, symbols
        self.state = "starting"
        self.total = self.done = self.cached = self.failed = 0
        self.grounded = self.fabricated = self.empty = 0
        self.last = None
        self.error = None
        self.started = time.time()
        self.cancel = threading.Event()
        self.recent: list = []

    def snapshot(self):
        el = time.time() - self.started
        fresh = self.done - self.cached
        rate = fresh / el if el > 0 and fresh > 0 else 0
        remaining = max(self.total - self.done, 0)
        return {"id": self.id, "world": self.world, "model": self.model, "state": self.state, "total": self.total,
                "done": self.done, "cached": self.cached, "failed": self.failed, "grounded": self.grounded,
                "fabricated": self.fabricated, "empty": self.empty, "last": self.last, "error": self.error,
                "elapsed_s": el, "eta_s": remaining / rate if rate else None, "recent": self.recent[-8:],
                "sleep": self.sleep}


_job: Optional[ExtractionJob] = None


def current_job() -> Optional[dict]:
    return _job.snapshot() if _job else None


def start_extraction(world: str, model: str, limit: int = 50, sleep: float = 0.0, since: Optional[str] = None,
                     symbols: Optional[list] = None) -> dict:
    global _job
    with _lock:
        if _job and _job.state in ("starting", "running"):
            raise RuntimeError("An extraction is already running. Stop it first.")
        w = get_world(world)
        job = ExtractionJob(world, model, int(limit), float(sleep), since, symbols)
        _job = job
    threading.Thread(target=_extract_worker, args=(job, w), daemon=True).start()
    return job.snapshot()


def stop_extraction() -> dict:
    if _job and _job.state in ("starting", "running"):
        _job.cancel.set()
        _job.state = "stopping"
    return current_job() or {}


def _extract_worker(job: ExtractionJob, w: World):
    conn = None
    try:
        conn = w.conn()
        pairs, _ = ev.select_pairs(conn, since=job.since, symbols=job.symbols)
        cached = {(r[0], r[1]) for r in conn.execute(
            "SELECT news_id, symbol FROM llm_events WHERE model=? AND prompt_hash=?",
            (job.model, ev.prompt_hash_for(job.model)))}
        todo_new = [p for p in pairs if (p[0], p[1]) not in cached][: job.limit]
        job.total = len(todo_new)
        job.state = "running"
        names = w.names
        for news_id, sym, title, summary in todo_new:
            if job.cancel.is_set():
                break
            try:
                row, was_cached = ev.extract_one(conn, news_id, sym, names.get(sym, sym), title, summary, job.model)
                job.cached += int(was_cached)
                job.grounded += int(row["quote_ok"] == 1)
                job.fabricated += int(row["quote_ok"] == 0)
                job.empty += int(row["quote_ok"] == -1)
                job.last = {"symbol": sym, "title": title[:110], "quote_ok": row["quote_ok"],
                            "direction": row["direction"], "subject": row["subject"]}
                job.recent.append(job.last)
            except Exception as ex:                                  # one bad answer must not stop the batch
                job.failed += 1
                job.error = f"{type(ex).__name__}: {str(ex)[:160]}"
                if job.failed >= 5 and job.done == 0:
                    job.state = "error"
                    return
            job.done += 1
            if job.sleep:
                time.sleep(job.sleep)                                # lets a hot laptop breathe between answers
        job.state = "stopped" if job.cancel.is_set() else "finished"
    except Exception as ex:
        job.state, job.error = "error", f"{type(ex).__name__}: {str(ex)[:200]}"
    finally:
        if conn:
            conn.close()


def extract_with_budget(world: str, model: str, limit: int, sleep: float = 0.0, since: Optional[str] = None,
                        budget_s: float = 2400, max_failed: int = 15, poll: float = 5.0, log=print) -> dict:
    """Read articles, but stop cleanly when the time budget is spent or the model keeps failing.

    A hosted model on a free tier can rate-limit for hours. Stopping early keeps the rest of a scheduled job alive:
    everything read so far is saved (answers are cached), and the next run carries on from there.
    """
    start_extraction(world, model, limit, sleep, since, None)
    t0, why = time.time(), None
    while True:
        j = current_job() or {}
        if j.get("state") not in ("starting", "running"):
            break
        if time.time() - t0 > budget_s:
            why = f"time budget of {int(budget_s // 60)} min used up"
        elif j.get("failed", 0) >= max_failed:
            why = f"{j.get('failed')} failed calls (model limit reached?)"
        if why:
            log(f"   stopping: {why}")
            stop_extraction()
            while (current_job() or {}).get("state") in ("starting", "running"):
                time.sleep(0.5)
            break
        log(f"   {j.get('done', 0)}/{j.get('total', '?')}  failed={j.get('failed', 0)}")
        time.sleep(poll)
    j = dict(current_job() or {})
    j["stopped_because"] = why
    return j


def extraction_plan(world: str, model: str, since: Optional[str] = None) -> dict:
    w = get_world(world)
    c = w.conn()
    pairs, n_total = ev.select_pairs(c, since=since)
    done = {(r[0], r[1]) for r in c.execute("SELECT news_id, symbol FROM llm_events WHERE model=? AND prompt_hash=?",
                                           (model, ev.prompt_hash_for(model)))}
    c.close()
    left = sum(1 for p in pairs if (p[0], p[1]) not in done)
    return {"eligible": len(pairs), "already_read": len(pairs) - left, "to_read": left, "tagged_pairs": n_total,
            "model": model}


# ------------------------------------------------------------------------------------------- hypotheses
def _latest(runs: list, strategy: str, model: Optional[str] = None):
    for r in runs:
        if r.get("strategy") == strategy and (model is None or r.get("model") == model):
            return r
    return None


def hypotheses(world: str, model: str) -> dict:
    w = get_world(world)
    ev_df = _events_for(w, model)
    c = w.conn()
    n_pairs = c.execute("SELECT COUNT(*) FROM news_entities").fetchone()[0]
    c.close()
    runs = list_runs(world)
    T = H_THRESHOLDS
    out = []

    qb = quote_breakdown(ev_df)
    given = (qb.get("grounded", 0) + qb.get("fabricated", 0)) if qb.get("n") else 0
    share = qb.get("grounding_accuracy")
    verdict = "no data"
    if qb.get("n"):
        verdict = "needs more data" if given < T["min_pairs"] else ("supported" if share >= T["grounded_share"] else "not supported")
    out.append({"id": "H1", "title": "Quotes are real",
                "question": f"When the model gives a quote, is it in the article at least {T['grounded_share']:.0%} of the time?",
                "verdict": verdict, "n": given, "n_needed": T["min_pairs"],
                "evidence": [{"label": "Quotes found in article", "value": share, "fmt": "pct"},
                             {"label": "Made-up quotes", "value": qb.get("fabricated"), "fmt": "int"},
                             {"label": "No quote given", "value": qb.get("empty"), "fmt": "int"}]})

    # H2: IC of grounded events vs naive word list on the same article-company pairs
    ic_ev = ic_nv = None
    n2 = 0
    h2v = "no data"
    grounded_runs = _latest(runs, "grounded_agent", model)
    if grounded_runs:
        try:
            a = run_audit(world, grounded_runs["run_id"])
            ic_ev, n2 = (a["ic"] or {}).get("ic"), (a["ic"] or {}).get("n", 0)
            p, _ = _read_run(w, grounded_runs["run_id"])
            aud = [json.loads(l) for l in (p / "gate_audit.jsonl").read_text().splitlines() if l.strip()]
            from marketmind.analysis import dedupe_audit, fwd_return
            from marketmind.stats import rank_ic
            sc, fr = [], []
            for x in dedupe_audit(aud):
                if x["status"] not in ("used", "blocked:quote_not_in_article"):
                    continue
                r_ = fwd_return(w.prices, x["symbol"], x["date"], 1)
                if r_ is None:
                    continue
                sc.append(lexicon_score(x["title"])[0])
                fr.append(r_)
            ic_nv = rank_ic(sc, fr)
            if n2 < T["min_pairs"]:
                h2v = "needs more data"
            elif ic_ev is not None and ic_nv is not None:
                h2v = "supported" if ic_ev > ic_nv else "not supported"
        except Exception:
            pass
    out.append({"id": "H2", "title": "Better signal than a word list",
                "question": "Does the model's score rank next-day returns better than counting positive and negative words?",
                "verdict": h2v, "n": n2, "n_needed": T["min_pairs"],
                "evidence": [{"label": "Rank IC, grounded events", "value": ic_ev, "fmt": "num"},
                             {"label": "Rank IC, word list", "value": ic_nv, "fmt": "num"}]})

    ung = _latest(runs, "ungrounded_llm", model)
    h3v, h3e = "needs both runs", []
    if grounded_runs and ung:
        g, u = grounded_runs["metrics"], ung["metrics"]
        h3e = [{"label": "Max drawdown, grounded", "value": g["max_drawdown"], "fmt": "pct"},
               {"label": "Max drawdown, ungrounded", "value": u["max_drawdown"], "fmt": "pct"}]
        cmp_ = compare_runs(world, [grounded_runs["run_id"], ung["run_id"]])
        pd_ = cmp_["paired"]
        h3e.append({"label": "Sharpe difference (95% CI low)", "value": pd_["ci"][0], "fmt": "num"})
        h3v = "supported" if g["max_drawdown"] > u["max_drawdown"] and pd_["sharpe_diff"] > 0 else \
              "not supported" if g["max_drawdown"] <= u["max_drawdown"] else "inconclusive"
        if (g["n_trades"] or 0) < 30:
            h3v = "needs more data"
    out.append({"id": "H3", "title": "The evidence gate reduces losses",
                "question": "Does requiring a verified quote give a shallower drawdown than trusting the model blindly?",
                "verdict": h3v, "n": (grounded_runs or {}).get("metrics", {}).get("n_trades", 0) if grounded_runs else 0,
                "n_needed": 30, "evidence": h3e})

    ctl = _latest(runs, "entity_swap_control", model)
    h4v, h4e = "needs a run", []
    if ctl:
        rr = get_run(world, ctl["run_id"])
        lo, hi = rr["stats"]["sharpe_ci"]
        h4e = [{"label": "Sharpe of control", "value": rr["stats"]["sharpe"], "fmt": "num"},
               {"label": "95% CI low", "value": lo, "fmt": "num"}, {"label": "95% CI high", "value": hi, "fmt": "num"}]
        if lo is None:
            h4v = "needs more data"
        else:
            h4v = "passed" if lo <= 0 else "failed: control shows a positive edge"
    out.append({"id": "H4", "title": "Controls find nothing",
                "question": "With events attached to the wrong company, does the strategy find no positive edge? (Losing money to costs is the expected result.)",
                "verdict": h4v, "n": (ctl or {}).get("metrics", {}).get("n_trades", 0) if ctl else 0, "n_needed": 30,
                "evidence": h4e})

    h5v, h5e = "needs a run", []
    if grounded_runs:
        rr = get_run(world, grounded_runs["run_id"])
        m = rr["metrics"]
        dsr = rr["stats"]["deflated_sharpe"]
        h5e = [{"label": "P&L before costs", "value": m["gross_pnl"], "fmt": "inr"},
               {"label": "Costs paid", "value": m["total_costs"], "fmt": "inr"},
               {"label": "P&L after costs", "value": m["net_pnl"], "fmt": "inr"},
               {"label": "Deflated Sharpe", "value": dsr, "fmt": "num"}]
        h5v = "needs more data" if dsr is None else ("supported" if (m["net_pnl"] > 0 and dsr >= T["dsr"]) else "not supported")
    out.append({"id": "H5", "title": "Edge survives costs",
                "question": f"After Indian trading costs and correcting for the runs tried, is the Sharpe credible (deflated Sharpe at least {T['dsr']:.2f})?",
                "verdict": h5v, "n": get_run(world, grounded_runs["run_id"])["stats"]["n_days"] if grounded_runs else 0,
                "n_needed": 120, "evidence": h5e})

    by_model: dict = {}
    for r in runs:
        if r.get("strategy") == "grounded_agent" and r.get("model") and r["model"] not in by_model:
            by_model[r["model"]] = r["metrics"]["sharpe"]
    h6e = [{"label": f"Sharpe, {k}", "value": v, "fmt": "num"} for k, v in by_model.items()]
    signs = {np.sign(v) for v in by_model.values() if v is not None}
    h6v = "needs 2+ models" if len(by_model) < 2 else ("supported" if len(signs) == 1 else "not supported")
    out.append({"id": "H6", "title": "Works across model sizes",
                "question": "Do a larger and a smaller model give the same direction of result?",
                "verdict": h6v, "n": len(by_model), "n_needed": 2, "evidence": h6e})

    def compare(a, b):
        if not a or not b:
            return "needs both runs", [], 0
        n = min(a["metrics"]["n_trades"] or 0, b["metrics"]["n_trades"] or 0)
        pdf = compare_runs(world, [a["run_id"], b["run_id"]])["paired"]
        ev_ = [{"label": "Sharpe difference", "value": pdf["sharpe_diff"], "fmt": "num"},
               {"label": "95% range low", "value": pdf["ci"][0], "fmt": "num"},
               {"label": "95% range high", "value": pdf["ci"][1], "fmt": "num"}]
        if n < 30 or nul_(pdf["ci"][0]):
            return "needs more data", ev_, n
        return ("supported" if pdf["ci"][0] > 0 else "not supported" if pdf["ci"][1] < 0 else "inconclusive"), ev_, n

    nul_ = lambda x: x is None or (isinstance(x, float) and math.isnan(x))
    hyb = _latest(runs, "hybrid_news_price", model)
    v7, e7, n7 = compare(hyb, grounded_runs)
    out.append({"id": "H7", "title": "Price trend improves the news signal",
                "question": "Does checking the news against the price trend beat the news alone? Run both with the same hold days for a fair test.",
                "verdict": v7, "n": n7, "n_needed": 30, "evidence": e7})
    v8, e8, n8 = compare(hyb, _latest(runs, "price_trend"))
    out.append({"id": "H8", "title": "News adds to price rules",
                "question": "Does the news and price blend beat the price trend rule alone? Run both with the same hold days.",
                "verdict": v8, "n": n8, "n_needed": 30, "evidence": e8})

    return _clean({"model": model, "items": out, "funnel": funnel_from_events(ev_df, n_pairs),
                   "quote": qb, "thresholds": T})


# ------------------------------------------------------------------------------------- today's signals
def _next_session(w: World) -> pd.Timestamp:
    last = max(d.index.max() for d in w.prices.values())
    if w.name == "demo":                                            # demo news stops at the last price day: replay it
        return last
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    today = now.normalize()
    if now.hour >= int(w.cfg["timing"]["decision_time"].split(":")[0]):   # today's 09:00 decision has already passed
        today += pd.Timedelta(days=1)
    d = max(today, last + pd.Timedelta(days=1))
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d


def daily_signals(world: str, strategy: str, model: str, as_of: Optional[str] = None,
                  overrides: Optional[dict] = None) -> dict:
    """What the strategy would do at 09:00 on the next session, with the risk gate applied to an empty book."""
    w = get_world(world)
    cfg = apply_overrides(w.cfg, overrides)
    t = pd.Timestamp(as_of) if as_of else _next_session(w)
    strat = make_strategy(w, strategy, model)
    view = MarketView(w.prices, t)
    ctx = DecisionContext(date=t, decision_ts=decision_ts(t, cfg), market=view, news=w.news,
                          universe=list(w.prices), held=set(), lookback_hours=cfg["news"]["lookback_hours"])
    sigs = sorted(strat.generate(ctx), key=lambda s: abs(s.score) * s.confidence, reverse=True)
    cap = float(cfg["backtest"]["initial_capital"])
    gate = RiskGate(cfg["risk"])
    rows, new_today = [], 0
    for s in sigs:
        vol, adv = BacktestEngine._vol_adv(view, s.symbol)
        state = PortfolioState(equity=cap, cash=cap, gross_value=0.0, n_positions=0, held=set(),
                               new_trades_today=new_today, peak_equity=cap)
        g = gate.check(s, state, vol, adv)
        last_close = float(w.prices[s.symbol]["close"].iloc[-1]) if s.symbol in w.prices else None
        shares = int(g.notional // last_close) if (g.allowed and last_close) else 0
        if g.allowed:
            new_today += 1
        rows.append({"symbol": s.symbol, "company": w.names.get(s.symbol, s.symbol), "score": s.score,
                     "confidence": s.confidence, "allowed": g.allowed, "reasons": list(g.reasons),
                     "notional": g.notional if g.allowed else 0, "ref_price": last_close, "shares": shares,
                     "evidence": s.evidence})
    n_art = len(w.news.available(decision_ts(t, cfg), cfg["news"]["lookback_hours"]))
    last_news = w.news.available(decision_ts(t, cfg))["available_at"].max() if len(w.news) else None
    note = None
    if n_art == 0:
        note = ("No articles in the 24 hours before the decision time. Import fresh news "
                "(python -m scripts.import_news), then read it in Extraction.")
    elif strategy in MODEL_STRATEGIES and not rows:
        note = "Articles exist but none has a stored model answer that passes the gates. Read them in Extraction."
    if w.name == "demo":
        note = note or "Demo: this replays the last day of the synthetic data,."
    return _clean({"date": str(t.date()), "decision_time": str(decision_ts(t, cfg)), "strategy": strategy,
                   "articles_in_window": n_art, "last_news": last_news, "signals": rows, "note": note,
                   "capital": cap, "paper_only": True})


def paper_log_path(w: World) -> Path:
    return w.results_dir / "paper_log.jsonl"


def record_signals(world: str, payload: dict) -> dict:
    """Append today's signals to the paper log (a record you can score later; no orders are ever sent)."""
    w = get_world(world)
    rows = [r for r in payload.get("signals", []) if r.get("allowed")]
    rec = {"recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"), "date": payload["date"], "strategy": payload["strategy"],
           "signals": [{k: r[k] for k in ("symbol", "score", "confidence", "notional", "ref_price", "shares")}
                       for r in rows]}
    with open(paper_log_path(w), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return {"saved": len(rows), "date": payload["date"]}


def paper_log(world: str, hold_days: int = 1) -> dict:
    """The recorded signals, scored with the open-to-open return once prices have arrived."""
    w = get_world(world)
    p = paper_log_path(w)
    entries = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    from marketmind.analysis import fwd_return
    out, wins, n, tot = [], 0, 0, 0.0
    for e in entries:
        sigs = []
        for s in e["signals"]:
            r = fwd_return(w.prices, s["symbol"], e["date"], hold_days)
            sigs.append({**s, "ret": r})
            if r is not None:
                n += 1
                wins += int(r > 0)
                tot += r
        out.append({**e, "signals": sigs})
    return _clean({"entries": out[::-1][:40], "scored": n, "hit_rate": (wins / n) if n else None,
                   "mean_return": (tot / n) if n else None})


# --------------------------------------------------------------------------------------------- settings
def get_settings() -> dict:
    cfg = load_config()
    return {"backtest": cfg["backtest"], "risk": cfg["risk"], "costs": cfg["costs"], "timing": cfg["timing"],
            "news": cfg["news"]}


def cost_preview(world: str, value: float, mode: str = "delivery") -> dict:
    from marketmind.costs import CostModel
    cm = CostModel.from_config(get_world(world).cfg)
    b, s = cm.compute("buy", value, mode), cm.compute("sell", value, mode)
    return _clean({"buy": b, "sell": s, "round_trip": b["total"] + s["total"],
                   "round_trip_pct": (b["total"] + s["total"]) / value if value else None})


# ------------------------------------------------------------------------------------------- data tasks
TASKS = {
    "fetch_prices": ["-m", "scripts.fetch_prices"],
    "import_news": ["-m", "scripts.import_news"],
    "import_news_nopull": ["-m", "scripts.import_news", "--no-pull"],
    "tag_news": ["-m", "scripts.tag_news"],
}
_task: dict = {"name": None, "state": "idle", "log": [], "started": None, "code": None}


def task_status() -> dict:
    return dict(_task, log=_task["log"][-60:])


def start_task(name: str) -> dict:
    """Run one of the project's own scripts in the background and keep its output for the page."""
    import subprocess
    import sys
    if name not in TASKS:
        raise ValueError(f"unknown task: {name}")
    with _lock:
        if _task["state"] == "running":
            raise RuntimeError("Another data task is still running.")
        _task.update(name=name, state="running", log=[], started=time.time(), code=None)

    def work():
        try:
            proc = subprocess.Popen([sys.executable, "-u"] + TASKS[name], cwd=str(ROOT), stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                _task["log"].append(line.rstrip()[:300])
                del _task["log"][:-400]
            proc.wait()
            _task.update(state="finished" if proc.returncode == 0 else "failed", code=proc.returncode)
        except Exception as ex:
            _task["log"].append(f"{type(ex).__name__}: {ex}")
            _task.update(state="failed", code=-1)
        finally:
            with _lock:
                _worlds.pop("real", None)                           # reload prices and news on next request

    threading.Thread(target=work, daemon=True).start()
    return task_status()


# ------------------------------------------------------------------------------------- simple outlook
CALL = 0.30        # smallest final score that counts as a call (the risk gate's minimum signal strength)


def _strength(score: float) -> str:
    a = abs(score)
    return "Strong" if a >= 0.7 else "Moderate" if a >= 0.45 else "Slight"


def _track_record(w: World, model: str, mode: str = "news", horizon: int = 1) -> Optional[dict]:
    """How past calls of this kind did, from the latest saved run of the matching strategy (None if no run)."""
    strategy = {"news": "grounded_agent", "price": "price_trend", "combined": "hybrid_news_price"}[mode]
    runs = [r for r in list_runs(w.name) if r.get("strategy") == strategy and (mode == "price" or r.get("model") == model)]
    if not runs:
        return None
    try:
        a = run_audit(w.name, runs[0]["run_id"], horizon)
    except Exception:
        return None
    row = next((g for g in a["evidence_gate"] if g["status"] == "used"), None) if mode == "news" else \
        next((g for g in a["risk_gate"] if g["reason"] == "executed"), None)
    if not row or not row["n"]:
        return None
    return {"n": row["n"], "right_share": row["hit_rate"], "avg_bps": row["mean_bps"], "horizon": horizon,
            "strategy": strategy}


def _ensure_demo_events(w: World):
    """Demo only: the word-list extractor is instant, so read every demo article the first time it is needed."""
    c = w.conn()
    have = c.execute("SELECT COUNT(*) FROM llm_events WHERE model=?", (ev.RULE_MODEL,)).fetchone()[0]
    if not have:
        names = w.names
        pairs, _ = ev.select_pairs(c)
        for nid, sym, title, summary in pairs:
            ev.extract_one(c, nid, sym, names.get(sym, sym), title, summary, ev.RULE_MODEL)
    c.close()


def _price_line(p: dict) -> str:
    return (f"{'Up' if p['ret20'] >= 0 else 'Down'} {abs(p['ret20']) * 100:.1f}% in 20 days; "
            f"{'above' if p['dist_sma50'] >= 0 else 'below'} its 50-day average")


def _outlook_for(world: str, model: str, as_of: Optional[str] = None, mode: str = "combined", limit: int = 8) -> dict:
    """Which stocks lean up or down for the next session, from news, price history, or both, with the reasoning.

    news      verified news only (grounded agent)
    price     previous prices only (volatility-adjusted trend)
    combined  0.6 x news + 0.4 x price when both exist; news alone or half-weight price alone otherwise
    """
    mode = mode if mode in ("combined", "news", "price") else "combined"
    w = get_world(world)
    cfg = w.cfg
    if w.name == "demo" and model == ev.RULE_MODEL:
        _ensure_demo_events(w)
    t = pd.Timestamp(as_of) if as_of else _next_session(w)
    if w.name == "demo" and not as_of:                               # demo: replay the busiest recent morning
        days = sorted({d for df in w.prices.values() for d in df.index})[-60:]
        t = max(days, key=lambda d: len(w.news.available(decision_ts(d, cfg), cfg["news"]["lookback_hours"])))
    strat = build_event_strategy("grounded_agent", _events_for(w, model), model)
    view = MarketView(w.prices, t)
    ctx = DecisionContext(date=t, decision_ts=decision_ts(t, cfg), market=view, news=w.news,
                          universe=list(w.prices), held=set(), lookback_hours=cfg["news"]["lookback_hours"])
    strat.generate(ctx)                                              # fills strat.audit with every article's fate
    n_art = len(w.news.available(decision_ts(t, cfg), cfg["news"]["lookback_hours"]))
    by_sym: dict = {}
    for a in strat.audit:
        by_sym.setdefault(a["symbol"], []).append(a)
    prow = {}
    for sym in w.prices:
        r = row_for(view, sym)
        if r is not None:
            prow[sym] = (describe(r), trend_score(r))
    gate = RiskGate(cfg["risk"])
    cap = float(cfg["backtest"]["initial_capital"])
    from marketmind.strategy import Signal
    stocks = {}
    for sym in set(by_sym) | set(prow):
        items = by_sym.get(sym, [])
        used = [i for i in items if i["status"] == "used"]
        n = float(np.mean([i["item_score"] for i in used])) if used else None
        nconf = min(1.0, 0.5 + 0.25 * len(used)) if used else 0.0
        pdesc, p = prow.get(sym, (None, None))
        agree, basis = None, "none"
        final, conf = 0.0, 0.0
        if mode == "news" and n is not None:
            final, conf, basis = n, nconf, "news"
        elif mode == "price" and p is not None:
            final, conf, basis = p, 0.5 + 0.5 * abs(p), "price"
        elif mode == "combined":
            if n is not None and p is not None:
                agree = (n > 0) == (p > 0)
                final, conf, basis = 0.6 * n + 0.4 * p, float(np.clip(nconf + (0.15 if agree else -0.15), 0, 1)), "news+price"
            elif n is not None:
                final, conf, basis = n, nconf, "news"
            elif p is not None:
                final, conf, basis = 0.5 * p, 0.5 + 0.25 * abs(p), "price"
        direction = "rise" if final >= CALL else "fall" if final <= -CALL else "none"
        if direction == "none":
            verdict = {"kind": "none", "text": "News and price disagree, so no call." if agree is False
                       else "No clear lean, so no call." if basis != "none" else "No usable evidence, so no call."}
        else:
            verdict = {"kind": "avoid", "text": "Points down. This tool only buys, so the use is to avoid or sell, not to short."}
            if direction == "rise":
                vol, adv = BacktestEngine._vol_adv(view, sym)
                g = gate.check(Signal(symbol=sym, score=final, confidence=conf),
                               PortfolioState(equity=cap, cash=cap, gross_value=0.0, n_positions=0, held=set(),
                                              new_trades_today=0, peak_equity=cap), vol, adv)
                verdict = {"kind": "buy" if g.allowed else "blocked",
                           "text": ("Passes the risk checks: a paper buy of about ₹%s." % f"{int(g.notional):,}") if g.allowed
                           else "Points up, but the risk checks stop a buy: " + ", ".join(
                               r.replace("blocked:", "").replace("_", " ") for r in g.reasons) + "."}
        headline = next((i["title"] for i in used), "") or (_price_line(pdesc) if pdesc else "")
        stocks[sym] = {"symbol": sym, "company": w.names.get(sym, sym), "score": final, "confidence": conf,
                       "direction": direction, "strength": _strength(final) if direction != "none" else None,
                       "verdict": verdict, "n_used": len(used), "items": items, "news_score": n, "price_score": p,
                       "price": pdesc, "basis": basis, "agree": agree, "headline": headline}
    key = lambda s: abs(s["score"]) * s["confidence"]
    calls = [s for s in stocks.values() if s["direction"] != "none"]
    rises = sorted([s for s in calls if s["direction"] == "rise"], key=key, reverse=True)
    falls = sorted([s for s in calls if s["direction"] == "fall"], key=key, reverse=True)
    keep = {s["symbol"] for s in rises[:limit] + falls[:limit]} | {s["symbol"] for s in stocks.values() if s["items"]}
    shown = dict(sorted(((k, v) for k, v in stocks.items() if k in keep), key=lambda kv: -key(kv[1])))
    fields = ("symbol", "company", "score", "confidence", "strength", "n_used", "basis", "agree", "headline")
    brief = lambda s: {k: s[k] for k in fields}
    import os
    n_read = sum(1 for st in stocks.values() for i in st["items"] if i["status"] != "no_event_yet")
    last_px = max((d.index.max() for d in w.prices.values()), default=None)
    prev_day = (t - pd.offsets.BDay(1)).normalize()
    price_fresh = bool(last_px is not None and last_px >= prev_day)      # the bar for the day before is in
    return _clean({"n_read": n_read, "price_fresh": price_fresh, "public": os.environ.get("MM_PUBLIC") == "1" and not os.environ.get("MM_PASSWORD"), "date": str(t.date()), "articles_in_window": n_art, "world": world, "model": model, "mode": mode,
                   "rises": [brief(s) for s in rises[:limit]], "falls": [brief(s) for s in falls[:limit]],
                   "n_rises": len(rises), "n_falls": len(falls),
                   "ignored": sum(1 for s in stocks.values() if s["direction"] == "none" and s["items"]),
                   "stocks": shown, "track_record": _track_record(w, model, mode),
                   "no_data": len(w.prices) == 0 or (mode != "price" and len(w.news) == 0),
                   "diag": {"prices_last": max((d.index.max() for d in w.prices.values()), default=None),
                            "news_last": w.news.available(pd.Timestamp.now(tz="UTC"))["available_at"].max() if len(w.news) else None,
                            "waiting_to_read": int(strat.counts.get("no_event_yet", 0)),
                            "stored_answers": int(len(_events_for(w, model))),
                            "price_stocks": len(prow)}})


_OUTLOOK_CACHE: dict = {}
MIN_READ = 5          # a session's picks count as "ready" once at least this many of its articles have been read


def _ready(o: dict) -> bool:
    if o["mode"] == "price":
        return bool(o["price_fresh"]) and bool(o["rises"] or o["falls"])
    return o["n_read"] >= MIN_READ and bool(o["rises"] or o["falls"])


def outlook(world: str, model: str, as_of: Optional[str] = None, mode: str = "combined", limit: int = 8) -> dict:
    """The picks to show. After 09:00 India time the next session's window has only a few hours of news, so its
    picks are thin or empty until the nightly job has gathered and read more. Until the next session is ready,
    keep showing the most recent session that is (up to a week back), and say so."""
    key = (world, model, mode, limit)
    hit = _OUTLOOK_CACHE.get(key)
    if not as_of and hit and time.time() - hit[0] < 120:             # visitors share one answer for two minutes
        return hit[1]
    first = _outlook_for(world, model, as_of, mode, limit)
    result = first
    if not (as_of or world == "demo" or _ready(first)):
        t0 = pd.Timestamp(first["date"])
        for back in range(1, 6):
            t = (t0 - pd.offsets.BDay(back)).normalize()
            o = _outlook_for(world, model, str(t.date()), mode, limit)
            if _ready(o):
                o["fallback"] = {"next_date": first["date"], "showing": o["date"]}
                result = o
                break
    if not as_of:
        _OUTLOOK_CACHE[key] = (time.time(), result)
    return result