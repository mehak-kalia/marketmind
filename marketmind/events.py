"""Event extraction: (headline, company) -> a small structured judgement, cached in SQLite.

Every answer is stored keyed by (article, symbol, model, prompt version), so backtests are reproducible
and cost nothing the second time.

Grounding check: `evidence_quote` must be copied from the text. We verify that programmatically:
  quote_ok =  1  grounded   (the quote really appears in the text)
  quote_ok =  0  fabricated (the model quoted words that are not in the text)
  quote_ok = -1  empty      (the model offered no quote: it found no evidence; treated as abstaining)

Two kinds of model can fill the table:
  * a local LLM served by Ollama (the real thing, e.g. "qwen3.5:4b")
  * "rule-demo": a tiny word-list extractor that needs no LLM. It exists so the whole pipeline (and the web
    app) can be tried on any machine. It is NOT a language model; never report its numbers as LLM results.
"""
import hashlib
import html
import json
import re
import time
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel

MODEL = "qwen3.5:4b"
RULE_MODEL = "rule-demo"
ROUNDUP = re.compile(r"stocks? to (watch|buy)|top (gainers|losers)|market wrap|buzzing stocks|stocks in news", re.I)
MAX_COMPANIES = 3


class Event(BaseModel):
    # Field ORDER matters: the model fills these in order, so it must quote the text BEFORE it judges.
    evidence_quote: str          # 3-12 words copied exactly from the text; "" if the text has nothing specific
    subject: Literal["main_subject", "one_of_several", "passing_mention", "different_entity"]
    event_type: Literal["earnings", "guidance", "order_win", "regulatory_legal", "management", "mna_stake",
                        "analyst_rating", "dividend_buyback", "product_expansion", "price_move_only", "other",
                        "not_applicable"]
    direction: Literal["positive", "negative", "neutral"]    # likely effect on THIS company's share price
    magnitude: Literal["low", "medium", "high"]


SYSTEM = (
    "You are a careful equity analyst covering Indian stocks. You get a news text and ONE target company. "
    "Judge the news only as it affects that company's share price.\n\n"
    "Fill the fields in this order.\n"
    "1. evidence_quote: copy 3 to 12 words EXACTLY from the text that matter most for the target company. "
    "Never invent or reword. If the text says nothing specific about the target, use an empty string.\n"
    "2. subject:\n"
    "   - main_subject: the news is mainly about the target company (its results, orders, rates, price targets, "
    "analyst views, executives, stake sales, products).\n"
    "   - one_of_several: a list or roundup naming many companies.\n"
    "   - passing_mention: the target is named only in passing, e.g. as the customer of another company.\n"
    "   - different_entity: the name refers to something else (a namesake, an exam, another firm).\n"
    "3. event_type: pick the best fit; use not_applicable unless subject is main_subject. "
    "Price targets and rating changes are analyst_rating. A pure price move with no stated cause is price_move_only.\n"
    "4. direction and magnitude: for the target only. If subject is not main_subject, direction is neutral and "
    "magnitude is low. magnitude high only for material events.\n\n"
    "Examples (invented companies):\n"
    "Target Acme Ltd | Text: Acme Ltd bags Rs 500 crore order from Metro Rail\n"
    '{"evidence_quote":"Acme Ltd bags Rs 500 crore order","subject":"main_subject","event_type":"order_win",'
    '"direction":"positive","magnitude":"medium"}\n'
    "Target Beta Ltd | Text: Stocks to watch today: Acme, Beta, Gamma, Delta shares in focus\n"
    '{"evidence_quote":"","subject":"one_of_several","event_type":"not_applicable","direction":"neutral",'
    '"magnitude":"low"}\n'
    "Target Gamma Bank | Text: RRB Gamma exam date 2026 released\n"
    '{"evidence_quote":"","subject":"different_entity","event_type":"not_applicable","direction":"neutral",'
    '"magnitude":"low"}\n'
    "Answer with JSON only."
)

PROMPT_VERSION = "v2"
PROMPT_HASH = hashlib.sha1((PROMPT_VERSION + SYSTEM + json.dumps(Event.model_json_schema(), sort_keys=True))
                           .encode()).hexdigest()[:10]
RULE_HASH = "rule-v1"


def prompt_hash_for(model: str) -> str:
    return RULE_HASH if model == RULE_MODEL else PROMPT_HASH


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS llm_events (
    news_id TEXT NOT NULL, symbol TEXT NOT NULL, model TEXT NOT NULL, prompt_hash TEXT NOT NULL,
    about_company INTEGER, event_type TEXT, direction TEXT, magnitude TEXT, evidence_quote TEXT,
    quote_ok INTEGER, latency_s REAL, raw TEXT, created_at TEXT, subject TEXT,
    PRIMARY KEY (news_id, symbol, model, prompt_hash)
);
"""


def _ensure_schema(conn):
    conn.executescript(SCHEMA_SQL)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(llm_events)")]
    if "subject" not in cols:                       # table made by the v1 code: add the new column
        conn.execute("ALTER TABLE llm_events ADD COLUMN subject TEXT")


def article_text(title: str, summary: Optional[str]) -> str:
    s = re.sub(r"<[^>]+>", " ", html.unescape(summary or ""))
    s = re.sub(r"\s+", " ", s).strip()
    if not s or title[:40] in s:        # Google News snippets just repeat the headline
        return title
    return f"{title}. {s[:400]}"


def _norm(x: str) -> str:
    x = re.sub(r"\.{2,}|…", " ", x.lower())          # a trailing "..." is shortening, not fabrication
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s%₹.]", " ", x)).strip()


def quote_status(quote: str, text: str) -> int:
    """1 = every fragment of the quote is in the text, in order; 0 = something is not; -1 = empty quote.

    A quote with "..." inside is split into fragments, each checked in order (the model may skip words).
    """
    parts = [p for p in (_norm(x) for x in re.split(r"\.{2,}|…", quote or "")) if p]
    if not parts:
        return -1
    t, pos = _norm(text), 0
    for p in parts:
        i = t.find(p, pos)
        if i < 0:
            return 0
        pos = i + len(p)
    return 1


# ---------------------------------------------------------------------------------------------- rule-demo
_UP = {"surge", "surges", "jump", "jumps", "rally", "rallies", "gain", "gains", "beat", "beats", "record",
       "upgrade", "upgrades", "strong", "profit", "growth", "win", "wins", "order", "approval", "approves",
       "boost", "soar", "soars", "outperform", "bullish", "expansion", "dividend", "buyback", "bags"}
_DOWN = {"plunge", "plunges", "fall", "falls", "slump", "slumps", "miss", "misses", "downgrade", "downgrades",
         "weak", "loss", "losses", "probe", "fraud", "penalty", "ban", "raid", "cut", "cuts", "default",
         "bearish", "recall", "lawsuit", "resigns", "slide", "slides", "crash", "warning"}
_TYPES = [("analyst_rating", {"upgrade", "upgrades", "downgrade", "downgrades", "target", "outperform"}),
          ("earnings", {"profit", "results", "beats", "misses", "beat", "miss", "revenue", "earnings"}),
          ("order_win", {"order", "orders", "bags", "wins", "win", "contract"}),
          ("regulatory_legal", {"probe", "fraud", "penalty", "ban", "raid", "lawsuit", "regulator"}),
          ("dividend_buyback", {"dividend", "buyback"}),
          ("guidance", {"guidance", "outlook"})]


def rule_extract(company_name: str, symbol: str, text: str) -> dict:
    """Word-list stand-in for the LLM. Returns the same fields as `Event`."""
    words = text.split()
    low = [w.strip(".,:;!?\"'()[]").lower() for w in words]
    first = re.sub(r"[^\w]", "", company_name.split()[0]).lower() if company_name else ""
    named = (first and first in text.lower()) or symbol.lower() in text.lower()
    hits = [i for i, w in enumerate(low) if w in _UP or w in _DOWN]
    if not named:
        return {"evidence_quote": "", "subject": "passing_mention", "event_type": "not_applicable",
                "direction": "neutral", "magnitude": "low"}
    if not hits:
        return {"evidence_quote": "", "subject": "main_subject", "event_type": "price_move_only",
                "direction": "neutral", "magnitude": "low"}
    lo = max(0, hits[0] - 5)
    quote = " ".join(words[lo: lo + 10])
    pos = sum(low[i] in _UP for i in hits)
    neg = sum(low[i] in _DOWN for i in hits)
    direction = "positive" if pos > neg else "negative" if neg > pos else "neutral"
    kind = next((k for k, ws in _TYPES if ws & set(low)), "other")
    return {"evidence_quote": quote, "subject": "main_subject", "event_type": kind, "direction": direction,
            "magnitude": "low" if len(hits) == 1 else "medium" if len(hits) == 2 else "high"}


# ------------------------------------------------------------------------------------------------ storage
KEYS = ["about_company", "subject", "event_type", "direction", "magnitude", "evidence_quote", "quote_ok", "latency_s"]


def _store(conn, news_id, symbol, model, row, raw):
    conn.execute(
        "INSERT OR REPLACE INTO llm_events (news_id, symbol, model, prompt_hash, about_company, event_type, direction,"
        " magnitude, evidence_quote, quote_ok, latency_s, raw, created_at, subject)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,datetime('now'),?)",
        (news_id, symbol, model, prompt_hash_for(model), row["about_company"], row["event_type"], row["direction"],
         row["magnitude"], row["evidence_quote"], row["quote_ok"], row["latency_s"], raw, row["subject"]))
    conn.commit()


_SCHEMA_HINT = ("Return one JSON object with exactly these keys: evidence_quote (string), subject (one of "
                "main_subject, one_of_several, passing_mention, different_entity), event_type (one of earnings, guidance, "
                "order_win, regulatory_legal, management, mna_stake, analyst_rating, dividend_buyback, product_expansion, "
                "price_move_only, other, not_applicable), direction (positive, negative, neutral), magnitude (low, medium, high).")


def _json_only(raw: str) -> str:
    """Some hosted models wrap the JSON in code fences or add a sentence; keep just the object."""
    a, b = raw.find("{"), raw.rfind("}")
    return raw[a:b + 1] if a >= 0 and b > a else raw


def _api_chat(model: str, system: str, user: str) -> str:
    """One call to an OpenAI-compatible chat endpoint (Gemini, Groq, OpenRouter...). Retries when rate-limited."""
    import os
    import requests
    base = os.environ.get("MM_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai").rstrip("/")
    key = os.environ.get("MM_LLM_API_KEY")
    if not key:
        raise RuntimeError("MM_LLM_API_KEY is not set")
    body = {"model": model, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    for attempt in range(6):
        r = requests.post(base + "/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body, timeout=90)
        if r.status_code in (429, 500, 502, 503, 504):        # free tiers rate-limit: wait and try again
            time.sleep(min(60, 4 * 2 ** attempt))
            continue
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    raise RuntimeError("the model API kept refusing (rate limit?)")


def extract_one(conn, news_id, symbol, company_name, title, summary, model=MODEL):
    """Returns (row_dict, was_cached). Raises on model/JSON failure so the caller can count it."""
    _ensure_schema(conn)
    hit = conn.execute(
        f"SELECT {', '.join(KEYS)} FROM llm_events WHERE news_id=? AND symbol=? AND model=? AND prompt_hash=?",
        (news_id, symbol, model, prompt_hash_for(model))).fetchone()
    if hit:
        return dict(zip(KEYS, hit)), True

    text = article_text(title, summary)
    t0 = time.time()
    if model == RULE_MODEL:
        ev, raw = rule_extract(company_name, symbol, text), "rule-demo"
        # Weak real LLMs sometimes reword a quote instead of copying it. To give the gate something to catch,
        # the demo extractor rewords about 12% of its quotes (chosen by a hash of the article id: repeatable).
        if ev["evidence_quote"] and int(hashlib.sha1(news_id.encode()).hexdigest()[:4], 16) % 100 < 12:
            w = ev["evidence_quote"].split()
            w.insert(len(w) // 2, "reportedly")
            ev["evidence_quote"] = " ".join(w)
    elif model.startswith("api:"):                           # a hosted model (free API): same prompt, same checks
        user = f"Target: {company_name} ({symbol}) | Text: {text}"
        raw = _api_chat(model[4:], SYSTEM + "\n" + _SCHEMA_HINT, user)
        ev = json.loads(Event.model_validate_json(_json_only(raw)).model_dump_json())
    else:
        import ollama                                        # imported late: the app runs without Ollama installed
        user = f"Target: {company_name} ({symbol}) | Text: {text}"
        kwargs = dict(model=model, messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                      format=Event.model_json_schema(), options={"temperature": 0, "num_ctx": 2048})
        try:
            resp = ollama.chat(think=False, **kwargs)        # thinking models: switch thinking off (it is slow)
        except Exception as ex:
            if "think" not in str(ex).lower():
                raise
            resp = ollama.chat(**kwargs)                     # models without a thinking mode reject the flag
        raw = resp.message.content
        ev = json.loads(Event.model_validate_json(raw).model_dump_json())
    row = {"about_company": int(ev["subject"] == "main_subject"), "subject": ev["subject"],
           "event_type": ev["event_type"], "direction": ev["direction"], "magnitude": ev["magnitude"],
           "evidence_quote": ev["evidence_quote"], "quote_ok": quote_status(ev["evidence_quote"], text),
           "latency_s": time.time() - t0}
    _store(conn, news_id, symbol, model, row, raw)
    return row, False


# ----------------------------------------------------------------------------------------------- helpers
def select_pairs(conn, seed: int = 1, since: Optional[str] = None, symbols: Optional[list] = None):
    """(news_id, symbol, title, summary) pairs worth sending to a model: tagged, not a roundup, <= 3 companies."""
    q = "SELECT n.id, e.symbol, n.title, n.summary, n.available_at FROM news n JOIN news_entities e ON e.news_id = n.id"
    rows = conn.execute(q).fetchall()
    n_tags = Counter(r[0] for r in rows)
    out = [r[:4] for r in rows
           if n_tags[r[0]] <= MAX_COMPANIES and not ROUNDUP.search(r[2])
           and (since is None or r[4] >= since) and (not symbols or r[1] in symbols)]
    import random
    random.Random(seed).shuffle(out)
    return out, len(rows)


def load_events(conn, model: str) -> pd.DataFrame:
    """All stored events for a model (current prompt only), with the article id and symbol as columns."""
    _ensure_schema(conn)
    return pd.read_sql_query(
        "SELECT news_id, symbol, subject, event_type, direction, magnitude, evidence_quote, quote_ok, latency_s "
        "FROM llm_events WHERE model=? AND prompt_hash=?", conn, params=(model, prompt_hash_for(model)))
