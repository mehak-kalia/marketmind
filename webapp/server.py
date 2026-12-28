"""MarketMind web app: a thin JSON API over marketmind.services, plus the static single-page UI.

Run:  python -m scripts.serve      (opens http://127.0.0.1:8000)
Paper trading and backtests only. Nothing here can place an order.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from marketmind import events as ev
from marketmind import services as S
from marketmind.quant import HybridNewsPrice

HYBRID_HOLD = HybridNewsPrice.default_hold

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="MarketMind AI", docs_url="/api/docs", redoc_url=None)


PUBLIC = os.environ.get("MM_PUBLIC") == "1"
ADMIN_PASSWORD = os.environ.get("MM_PASSWORD", "")


def _is_admin(request) -> bool:
    """True when the request carries the owner's password (HTTP Basic, any user name)."""
    import base64
    import hmac
    h = request.headers.get("authorization", "")
    if not ADMIN_PASSWORD or not h.lower().startswith("basic "):
        return False
    try:
        pw = base64.b64decode(h[6:]).decode().split(":", 1)[1]
    except Exception:
        return False
    return hmac.compare_digest(pw, ADMIN_PASSWORD)


@app.middleware("http")
async def _guard(request, call_next):
    """Hosted copy. Anyone may read the simple view. The Lab and every action that starts a job, changes settings or
    deletes a run needs the owner's password. With no password set, public mode is fully read-only."""
    from fastapi.responses import Response
    writes = request.method not in ("GET", "HEAD", "OPTIONS")
    owner_only = writes or request.url.path.startswith("/lab")
    if ADMIN_PASSWORD and owner_only and not _is_admin(request):
        return Response("Owner password needed.", status_code=401, headers={"WWW-Authenticate": 'Basic realm="MarketMind"'})
    if PUBLIC and not ADMIN_PASSWORD and writes:
        return JSONResponse({"detail": "This is a public read-only copy. Run it yourself to start jobs."}, status_code=403)
    return await call_next(request)


@app.exception_handler(FileNotFoundError)
async def _nf(_, ex):
    return JSONResponse({"detail": f"Not found: {ex}"}, status_code=404)


@app.exception_handler(ValueError)
async def _bad(_, ex):
    return JSONResponse({"detail": str(ex)}, status_code=400)


@app.exception_handler(RuntimeError)
async def _busy(_, ex):
    return JSONResponse({"detail": str(ex)}, status_code=409)


@app.get("/api/status")
def status(world: str = "real"):
    return S.status(world)


@app.get("/api/strategies")
def strategies():
    from marketmind.baselines import REGISTRY
    group = {"hybrid_news_price": "News and price", "grounded_agent": "News", "ungrounded_llm": "News",
             "entity_swap_control": "News", "naive_sentiment": "Reference", "momentum": "Reference"}
    out = [{"id": k, "label": v, "needs_model": k in S.MODEL_STRATEGIES, "group": group.get(k, "Price history"),
            "default_hold": getattr(REGISTRY.get(k), "default_hold", None) or
            (HYBRID_HOLD if k == "hybrid_news_price" else None)} for k, v in S.STRATEGY_LABELS.items()]
    order = ["hybrid_news_price", "grounded_agent", "ungrounded_llm", "entity_swap_control"] + S.PRICE_STRATEGIES + \
            ["naive_sentiment", "momentum"]
    return sorted(out, key=lambda r: order.index(r["id"]))


@app.get("/api/models")
def models(world: str = "real"):
    st = S.status(world)
    stored = [m["model"] for m in st["models"]]
    ol = st["ollama"]
    names = list(dict.fromkeys(stored + (ol["models"] if ol["running"] else [])))
    if world == "demo":
        names = [ev.RULE_MODEL] + [n for n in names if n != ev.RULE_MODEL]
    elif ev.RULE_MODEL not in names:
        names.append(ev.RULE_MODEL)
    default = ev.RULE_MODEL if world == "demo" else (ev.MODEL if ev.MODEL in names else (names[0] if names else ev.MODEL))
    if ev.MODEL not in names and world == "real":
        names.insert(0, ev.MODEL)
    return {"models": names, "default": default, "ollama": ol, "stored": st["models"],
            "rule_model": ev.RULE_MODEL}


@app.get("/api/settings")
def settings():
    return S.get_settings()


@app.get("/api/cost")
def cost(value: float = 100000, mode: str = "delivery", world: str = "real"):
    return S.cost_preview(world, value, mode)


@app.post("/api/backtest")
def backtest(body: dict = Body(...)):
    return S.run_backtest(body.get("world", "real"), body["strategy"], body.get("model") or ev.MODEL,
                          body.get("overrides"), body.get("label", ""))


@app.get("/api/runs")
def runs(world: str = "real"):
    return S.list_runs(world)


@app.get("/api/runs/{run_id}")
def run(run_id: str, world: str = "real"):
    return S.get_run(world, run_id)


@app.delete("/api/runs/{run_id}")
def run_delete(run_id: str, world: str = "real"):
    return {"deleted": S.delete_run(world, run_id)}


@app.get("/api/runs/{run_id}/audit")
def run_audit(run_id: str, world: str = "real", horizon: int = 1):
    return S.run_audit(world, run_id, horizon)


@app.post("/api/compare")
def compare(body: dict = Body(...)):
    return S.compare_runs(body.get("world", "real"), body["ids"])


@app.get("/api/news")
def news(world: str = "real", model: str = ev.MODEL, q: str = "", symbol: str = "", gate: str = "all",
         offset: int = 0, limit: int = 30):
    return S.news_page(world, model, q, symbol, gate, offset, min(limit, 100))


@app.get("/api/symbols")
def symbols(world: str = "real"):
    w = S.get_world(world)
    return [{"symbol": s, "name": n} for s, n in w.names.items()]


@app.get("/api/extraction/plan")
def extraction_plan(world: str = "real", model: str = ev.MODEL, since: Optional[str] = None):
    return S.extraction_plan(world, model, since or None)


@app.post("/api/extraction/start")
def extraction_start(body: dict = Body(...)):
    return S.start_extraction(body.get("world", "real"), body.get("model") or ev.MODEL, int(body.get("limit", 50)),
                              float(body.get("sleep", 0)), body.get("since") or None, body.get("symbols") or None)


@app.post("/api/extraction/stop")
def extraction_stop():
    return S.stop_extraction()


@app.get("/api/extraction/status")
def extraction_status():
    return S.current_job() or {"state": "idle"}


@app.get("/api/hypotheses")
def hypotheses(world: str = "real", model: str = ev.MODEL):
    return S.hypotheses(world, model)


@app.get("/api/signals")
def signals(world: str = "real", strategy: str = "grounded_agent", model: str = ev.MODEL, as_of: str = ""):
    return S.daily_signals(world, strategy, model, as_of or None)


@app.post("/api/signals/record")
def signals_record(body: dict = Body(...)):
    return S.record_signals(body.get("world", "real"), body["payload"])


@app.get("/api/paper")
def paper(world: str = "real", hold_days: int = 1):
    return S.paper_log(world, hold_days)


@app.get("/api/tasks")
def tasks():
    return S.task_status()


@app.post("/api/tasks/{name}")
def task_start(name: str):
    return S.start_task(name)


@app.get("/api/outlook")
def outlook(world: str = "real", model: str = "", as_of: str = "", mode: str = "combined"):
    if not model:
        names = [m["model"] for m in S.status(world)["models"]]
        model = ev.RULE_MODEL if world == "demo" else (names[0] if names else ev.MODEL)
    return S.outlook(world, model, as_of or None, mode)


@app.get("/")
def index():
    return FileResponse(STATIC / "simple.html", headers={"Cache-Control": "no-store"})


@app.get("/lab")
def lab():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")
