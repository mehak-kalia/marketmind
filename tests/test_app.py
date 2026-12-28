"""Tests for the event strategies, statistics, services and web API. They use the synthetic world only."""
import numpy as np
import pandas as pd
import pytest

from marketmind import events as ev
from marketmind import services as S
from marketmind.stats import deflated_sharpe, paired_diff_ci, sharpe_ci


def test_quote_status_fragments_and_empty():
    text = "Acme Ltd bags Rs 500 crore order from Metro Rail"
    assert ev.quote_status("Acme Ltd bags Rs 500 crore order", text) == 1
    assert ev.quote_status("Acme Ltd ... Metro Rail", text) == 1          # skipped words are allowed
    assert ev.quote_status("Metro Rail ... Acme Ltd", text) == 0          # but order matters
    assert ev.quote_status("Acme wins Rs 900 crore order", text) == 0     # invented words fail
    assert ev.quote_status("", text) == -1


def test_rule_demo_extractor_and_cache(tmp_path):
    from marketmind.db import connect
    conn = connect(tmp_path / "t.db")
    row, cached = ev.extract_one(conn, "n1", "ACME", "Acme Ltd", "Acme shares surge on strong profit", "", ev.RULE_MODEL)
    assert not cached and row["direction"] == "positive"
    _, cached2 = ev.extract_one(conn, "n1", "ACME", "Acme Ltd", "Acme shares surge on strong profit", "", ev.RULE_MODEL)
    assert cached2


@pytest.fixture(scope="module")
def demo():
    w = S.get_world("demo")
    S.start_extraction("demo", ev.RULE_MODEL, limit=5000)
    import time
    while S.current_job()["state"] in ("starting", "running"):
        time.sleep(0.2)
    return w


def test_grounded_never_trades_on_fabricated_quotes(demo):
    r = S.run_backtest("demo", "grounded_agent", ev.RULE_MODEL, {"end": "2025-09-30"})
    p, _ = S._read_run(demo, r["run_id"])
    import json
    audit = [json.loads(l) for l in (p / "gate_audit.jsonl").read_text().splitlines()]
    assert any(a["status"] == "blocked:quote_not_in_article" for a in audit)
    for d in (json.loads(l) for l in (p / "decisions.jsonl").read_text().splitlines()):
        for e in d["evidence"]:
            assert e["quote_ok"] == 1
    S.delete_run("demo", r["run_id"])


def test_ungrounded_trades_more_than_grounded(demo):
    g = S.run_backtest("demo", "grounded_agent", ev.RULE_MODEL, {"end": "2025-09-30"})
    u = S.run_backtest("demo", "ungrounded_llm", ev.RULE_MODEL, {"end": "2025-09-30"})
    assert u["metrics"]["n_trades"] >= g["metrics"]["n_trades"]
    for r in (g, u):
        S.delete_run("demo", r["run_id"])


def test_services_pages_work(demo):
    assert S.status("demo")["news"]["articles"] > 0
    h = S.hypotheses("demo", ev.RULE_MODEL)
    assert [i["id"] for i in h["items"]] == ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8"]
    d = S.daily_signals("demo", "grounded_agent", ev.RULE_MODEL)
    assert d["paper_only"] is True
    assert S.news_page("demo", ev.RULE_MODEL, limit=3)["items"]


def test_stats_sanity():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.01, 400)
    noise = noise - noise.mean()                                          # exactly zero average: true Sharpe 0
    lo, hi = sharpe_ci(noise)
    assert lo < 0 < hi                                                    # pure noise: range straddles zero
    assert deflated_sharpe(noise + 0.004, n_trials=1) > deflated_sharpe(noise + 0.004, n_trials=50)
    d, a, b = paired_diff_ci(noise, noise)
    assert d == 0 and a <= 0 <= b


def test_api_roundtrip(demo):
    from fastapi.testclient import TestClient
    from webapp.server import app
    c = TestClient(app)
    assert c.get("/").status_code == 200
    assert c.get("/api/status?world=demo").json()["world"] == "demo"
    r = c.post("/api/backtest", json={"world": "demo", "strategy": "naive_sentiment", "overrides": {"end": "2025-06-30"}})
    assert r.status_code == 200
    rid = r.json()["run_id"]
    assert c.get(f"/api/runs/{rid}?world=demo").status_code == 200
    assert c.delete(f"/api/runs/{rid}?world=demo").status_code == 200
    assert c.get("/api/runs/nope?world=demo").status_code == 404
    assert c.post("/api/tasks/rm_everything").status_code == 400


def test_outlook_and_simple_page(demo):
    S.run_backtest("demo", "grounded_agent", ev.RULE_MODEL, {"end": "2025-09-30"})
    o = S.outlook("demo", ev.RULE_MODEL, mode="news")
    assert all(s["score"] > 0 for s in o["rises"]) and all(s["score"] < 0 for s in o["falls"])
    for sym in [s["symbol"] for s in o["rises"] + o["falls"]]:
        assert o["stocks"][sym]["items"]                                   # every call can be explained
    from fastapi.testclient import TestClient
    from webapp.server import app
    c = TestClient(app)
    assert "How it decided" in c.get("/").text and c.get("/lab").status_code == 200
    assert c.get("/api/outlook?world=demo").json()["date"]
