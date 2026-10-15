import random

import pandas as pd

from marketmind.db import connect
from marketmind.entities import tag_all

symbols = pd.read_csv("data/nifty50.csv")["symbol"].tolist()
total, tagged = tag_all(symbols)
print(f"articles={total}  tagged={tagged} ({tagged/total:.0%})  untagged={total - tagged}")

conn = connect()
counts = dict(conn.execute("SELECT symbol, COUNT(*) FROM news_entities GROUP BY symbol").fetchall())
print("\nzero-article symbols:", [s for s in symbols if s not in counts])
print("lowest:", sorted(counts.items(), key=lambda x: x[1])[:8])
print("highest:", sorted(counts.items(), key=lambda x: -x[1])[:8])

print("\n--- precision spot-check (read these!) ---")
for sym in ["TRENT", "BSE", "ITC", "SBIN", "ETERNAL", "TITAN", "TMPV"]:
    rows = conn.execute(
        "SELECT n.title FROM news n JOIN news_entities e ON e.news_id = n.id WHERE e.symbol = ?", (sym,)
    ).fetchall()
    print(f"\n[{sym}] {len(rows)} articles")
    for (t,) in random.sample(rows, min(5, len(rows))):
        print("  -", t[:110])