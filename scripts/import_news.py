"""Load the articles the cloud collector saved (news_raw/*.jsonl) into your local database, then re-tag.

  python -m scripts.import_news            # git pull, import, tag
  python -m scripts.import_news --no-pull  # skip the git pull
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from marketmind.db import connect
from marketmind.entities import tag_all

if "--no-pull" not in sys.argv:
    subprocess.run(["git", "pull", "--rebase", "--autostash"], check=False)

conn = connect()
before = conn.execute("SELECT COUNT(*) FROM news").fetchone()[0]
SQL = ("INSERT OR IGNORE INTO news (id, source, title, summary, url, published_at, fetched_at, available_at) "
       "VALUES (:id, :source, :title, :summary, :url, :published_at, :fetched_at, :available_at)")
files = sorted(Path("news_raw").glob("*.jsonl"))      # oldest first, so the first-seen copy of an article wins
for p in files:
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    conn.executemany(SQL, rows)
conn.commit()
after = conn.execute("SELECT COUNT(*) FROM news").fetchone()[0]
print(f"files={len(files)}  articles {before} -> {after}  (+{after - before})")

symbols = pd.read_csv("data/nifty50.csv")["symbol"].tolist()
total, tagged = tag_all(symbols)
print(f"tagging: {tagged}/{total} articles linked to a Nifty 50 stock")