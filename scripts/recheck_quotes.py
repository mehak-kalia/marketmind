"""Re-score stored answers with the current quote check (no model is run).

  python -m scripts.recheck_quotes
Use after upgrading the grounding check: it fixes quotes that were wrongly marked fabricated.
"""
from marketmind import events as ev
from marketmind.db import connect

conn = connect()
ev._ensure_schema(conn)
rows = conn.execute("SELECT l.news_id, l.symbol, l.model, l.prompt_hash, l.evidence_quote, l.quote_ok, n.title, n.summary "
                    "FROM llm_events l JOIN news n ON n.id = l.news_id").fetchall()
changed = 0
for nid, sym, model, ph, quote, old, title, summary in rows:
    new = ev.quote_status(quote, ev.article_text(title, summary))
    if new != old:
        conn.execute("UPDATE llm_events SET quote_ok=? WHERE news_id=? AND symbol=? AND model=? AND prompt_hash=?",
                     (new, nid, sym, model, ph))
        changed += 1
conn.commit()
print(f"checked {len(rows)} answers, corrected {changed}")
