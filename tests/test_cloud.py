"""Hosted-model reader and public read-only mode."""
import importlib
import json
import sqlite3

import pytest

from marketmind import events as ev


class FakeResp:
    def __init__(self, status, content=""):
        self.status_code, self._c = status, content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return {"choices": [{"message": {"content": self._c}}]}


def test_api_model_goes_through_the_same_quote_check(monkeypatch):
    monkeypatch.setenv("MM_LLM_API_KEY", "k")
    text = "Acme Ltd bags Rs 500 crore order from Metro Rail"
    answers = [FakeResp(429), FakeResp(200, "```json\n" + json.dumps({
        "evidence_quote": "Acme Ltd bags Rs 500 crore order", "subject": "main_subject", "event_type": "order_win",
        "direction": "positive", "magnitude": "medium"}) + "\n```")]
    import requests
    monkeypatch.setattr(requests, "post", lambda *a, **k: answers.pop(0))
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    c = sqlite3.connect(":memory:")
    row, cached = ev.extract_one(c, "n1", "ACME", "Acme Ltd", text, "", "api:test-model")
    assert row["quote_ok"] == 1 and row["direction"] == "positive" and not cached
    assert ev.extract_one(c, "n1", "ACME", "Acme Ltd", text, "", "api:test-model")[1] is True   # cached second time


def test_api_model_with_invented_quote_is_caught(monkeypatch):
    monkeypatch.setenv("MM_LLM_API_KEY", "k")
    import requests
    bad = json.dumps({"evidence_quote": "Acme wins giant defence contract", "subject": "main_subject",
                      "event_type": "order_win", "direction": "positive", "magnitude": "high"})
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResp(200, bad))
    c = sqlite3.connect(":memory:")
    row, _ = ev.extract_one(c, "n2", "ACME", "Acme Ltd", "Acme Ltd bags Rs 500 crore order", "", "api:test-model")
    assert row["quote_ok"] == 0


def test_public_mode_blocks_writes_but_allows_reading(monkeypatch):
    monkeypatch.setenv("MM_PUBLIC", "1")
    import webapp.server as srv
    srv = importlib.reload(srv)
    from fastapi.testclient import TestClient
    c = TestClient(srv.app)
    assert c.get("/api/status?world=demo").status_code == 200
    r = c.post("/api/tasks/fetch_prices")
    assert r.status_code == 403 and "read-only" in r.json()["detail"]
    assert c.post("/api/extraction/start", json={}).status_code == 403
    assert c.delete("/api/runs/x?world=demo").status_code == 403
    monkeypatch.delenv("MM_PUBLIC")
    importlib.reload(srv)


def test_owner_password_protects_lab_and_actions(monkeypatch):
    import base64
    monkeypatch.setenv("MM_PASSWORD", "s3cret")
    import webapp.server as srv
    srv = importlib.reload(srv)
    from fastapi.testclient import TestClient
    c = TestClient(srv.app)
    ok = {"Authorization": "Basic " + base64.b64encode(b"me:s3cret").decode()}
    bad = {"Authorization": "Basic " + base64.b64encode(b"me:nope").decode()}
    assert c.get("/").status_code == 200 and c.get("/api/status?world=demo").status_code == 200   # public view is open
    assert c.get("/lab").status_code == 401 and c.get("/lab", headers=bad).status_code == 401
    assert c.get("/lab", headers=ok).status_code == 200
    assert c.post("/api/extraction/stop").status_code == 401
    assert c.post("/api/extraction/stop", headers=ok).status_code == 200
    monkeypatch.delenv("MM_PASSWORD")
    importlib.reload(srv)


def test_site_bundle_keeps_only_recent_news_and_unpacks_safely(tmp_path, monkeypatch):
    import sqlite3
    import tarfile
    from scripts import bundle
    root = tmp_path / "proj"
    (root / "data" / "prices").mkdir(parents=True)
    (root / "data" / "prices" / "A.csv").write_text("date,open,close\n")
    (root / "data" / "nifty50.csv").write_text("symbol\nA\n")
    db = root / "data" / "marketmind.db"
    from marketmind.db import connect
    c = connect(db)
    ev._ensure_schema(c)
    for i, day in enumerate(["2026-09-01", "2026-12-20", "2026-12-27"]):
        c.execute("INSERT INTO news VALUES (?,?,?,?,?,?,?,?)", (f"n{i}", "s", f"t{i}", "", "", day, day, day + "T01:00:00+00:00"))
        c.execute("INSERT INTO news_entities VALUES (?,?)", (f"n{i}", "A"))
    c.commit(); c.close()
    monkeypatch.setattr(bundle, "ROOT", root)
    monkeypatch.setattr(bundle, "DB", db)
    out = tmp_path / "site.tar.gz"
    bundle.pack("site", str(out), 30)
    dest = tmp_path / "dest"; dest.mkdir()
    monkeypatch.setattr(bundle, "ROOT", dest)
    bundle.unpack(str(out))
    n = sqlite3.connect(dest / "data" / "marketmind.db").execute("SELECT id FROM news ORDER BY id").fetchall()
    assert [r[0] for r in n] == ["n1", "n2"]                       # the September article is dropped
    assert (dest / "data" / "prices" / "A.csv").exists()
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as t:
        f = tmp_path / "x.txt"; f.write_text("x")
        t.add(f, arcname="../escape.txt")
    with pytest.raises(SystemExit):
        bundle.unpack(str(evil))


def test_reading_stops_cleanly_on_budget_and_on_repeated_failures(monkeypatch):
    from marketmind import services as S
    S.get_world("demo"); S._OUTLOOK_CACHE.clear()
    monkeypatch.setattr(S, "start_extraction", lambda *a, **k: None)
    state = {"n": 0, "stopped": False}

    def job():
        if state["stopped"]:
            return {"state": "stopped", "done": 3, "failed": state["n"]}
        state["n"] += 1
        return {"state": "running", "done": 3, "total": 300, "failed": state["n"] * 10}

    monkeypatch.setattr(S, "current_job", job)
    monkeypatch.setattr(S, "stop_extraction", lambda: state.update(stopped=True))
    out = S.extract_with_budget("demo", "m", 300, budget_s=1000, max_failed=15, poll=0.01, log=lambda m: None)
    assert state["stopped"] and "failed" in out["stopped_because"]

    state.update(n=0, stopped=False)
    monkeypatch.setattr(S, "current_job", lambda: {"state": "stopped" if state["stopped"] else "running", "done": 1, "failed": 0})
    out = S.extract_with_budget("demo", "m", 300, budget_s=0.05, poll=0.01, log=lambda m: None)
    assert state["stopped"] and "time budget" in out["stopped_because"]


def test_outlook_keeps_showing_the_last_ready_session(monkeypatch):
    from marketmind import services as S
    S._OUTLOOK_CACHE.clear()
    calls = []

    def fake(world, model, as_of=None, mode="combined", limit=8):
        d = as_of or "2026-12-31"
        calls.append(d)
        ready = d == "2026-12-30"                      # only the previous session has read news
        return {"date": d, "mode": mode, "n_read": 40 if ready else 1, "price_fresh": True,
                "rises": [{"symbol": "A"}] if ready else [], "falls": [], "stocks": {}}

    monkeypatch.setattr(S, "_outlook_for", fake)
    o = S.outlook("real", "m")
    assert o["date"] == "2026-12-30" and o["fallback"] == {"next_date": "2026-12-31", "showing": "2026-12-30"}
    S._OUTLOOK_CACHE.clear()
    # once the next session is ready it wins and there is no note
    monkeypatch.setattr(S, "_outlook_for", lambda w, m, a=None, mode="combined", limit=8:
                        {"date": a or "2026-12-31", "mode": mode, "n_read": 50, "price_fresh": True, "rises": [{}], "falls": [], "stocks": {}})
    assert "fallback" not in S.outlook("real", "m")
    S._OUTLOOK_CACHE.clear()
    # nothing ready anywhere: fall through to the next session's own (empty) answer, no crash
    monkeypatch.setattr(S, "_outlook_for", lambda w, m, a=None, mode="combined", limit=8:
                        {"date": a or "2026-12-31", "mode": mode, "n_read": 0, "price_fresh": False, "rises": [], "falls": [], "stocks": {}})
    assert S.outlook("real", "m")["date"] == "2026-12-31"