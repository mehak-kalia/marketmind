"""Run the local LLM over tagged (article, company) pairs. Safe to stop and restart: finished pairs are cached.

  python -m scripts.extract_events --limit 30            # small random sample to eyeball
  python -m scripts.extract_events --limit 500 --model qwen3.5:2b
Roundup articles ("stocks to watch", or 4+ companies tagged) are skipped: they are never the subject for a stock.
"""
import argparse
import random
import re
import time
from collections import Counter

import pandas as pd

from marketmind.db import connect
from marketmind.events import MODEL, PROMPT_HASH, extract_one

ROUNDUP = re.compile(r"stocks? to (watch|buy)|top (gainers|losers)|market wrap|buzzing stocks|stocks in news", re.I)
MAX_COMPANIES = 3

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=30)
ap.add_argument("--model", default=MODEL)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

conn = connect()
names = pd.read_csv("data/nifty50.csv").set_index("symbol")["name"].to_dict()
rows = conn.execute(
    "SELECT n.id, e.symbol, n.title, n.summary FROM news n JOIN news_entities e ON e.news_id = n.id").fetchall()
n_tags = Counter(r[0] for r in rows)
pairs = [r for r in rows if n_tags[r[0]] <= MAX_COMPANIES and not ROUNDUP.search(r[2])]
print(f"pairs total={len(rows)}  after skipping roundups={len(pairs)}  ({len(rows) - len(pairs)} skipped)")
random.Random(a.seed).shuffle(pairs)
pairs = pairs[: a.limit]
print(f"model={a.model}  prompt={PROMPT_HASH}  running={len(pairs)}\n")

stat = Counter()
lat = []
t_start = time.time()
for i, (nid, sym, title, summary) in enumerate(pairs, 1):
    try:
        row, was_cached = extract_one(conn, nid, sym, names.get(sym, sym), title, summary, a.model)
    except Exception as ex:
        stat["failed"] += 1
        print(f"[{i}/{len(pairs)}] {sym:10s} FAILED: {str(ex)[:100]}")
        continue
    stat["ok"] += 1
    stat[{1: "grounded", 0: "fabricated", -1: "empty"}[row["quote_ok"]]] += 1
    stat["subject:" + row["subject"]] += 1
    if not was_cached:
        lat.append(row["latency_s"])
    tag = {1: "quote OK", 0: "QUOTE NOT IN TEXT", -1: "no quote"}[row["quote_ok"]]
    print(f"[{i}/{len(pairs)}] {sym:10s} {row['subject']:16s} {row['direction']:8s} {row['magnitude']:6s} "
          f"{row['event_type']}\n      {title[:95]}\n      \"{row['evidence_quote']}\"  [{tag}]")

g, f, e = stat["grounded"], stat["fabricated"], stat["empty"]
print(f"\nok={stat['ok']} failed={stat['failed']}")
print(f"subjects: " + ", ".join(f"{k[8:]}={v}" for k, v in sorted(stat.items()) if k.startswith("subject:")))
print(f"quotes: grounded={g}  fabricated={f}  empty={e}")
if g + f:
    print(f"grounding accuracy (of quotes given) = {g / (g + f):.0%}")
if lat:
    print(f"avg latency {sum(lat)/len(lat):.1f}s/item  ->  ~{sum(lat)/len(lat)*1000/3600:.1f} h per 1,000 items")
print(f"wall time {time.time()-t_start:.0f}s")