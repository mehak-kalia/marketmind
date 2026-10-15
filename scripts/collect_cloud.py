"""Cloud collector: fetch all feeds and append NEW articles to news_raw/YYYY-MM-DD.jsonl.

Runs on GitHub Actions (no database there). Your Mac later loads these files with scripts/import_news.py.
fetched_at is the real time of the fetch, so delayed or skipped runs never corrupt the point-in-time record.
"""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import feedparser
import pandas as pd

from marketmind.news import FEEDS, FMT, _published, company_feed

RAW = Path("news_raw")


def known_ids(last_n_files: int = 7) -> set:
    ids = set()
    for p in sorted(RAW.glob("*.jsonl"))[-last_n_files:]:
        for line in p.read_text().splitlines():
            if line.strip():
                ids.add(json.loads(line)["id"])
    return ids


def main():
    RAW.mkdir(exist_ok=True)
    feeds = dict(FEEDS)
    for _, r in pd.read_csv("data/nifty50.csv").iterrows():
        feeds[f"gnews_{r['symbol']}"] = company_feed(r["name"])

    seen_ids = known_ids()
    new_rows, total_seen, failed = [], 0, []
    for source, url in feeds.items():
        try:
            parsed = feedparser.parse(url, agent="Mozilla/5.0")
        except Exception as ex:
            failed.append(source)
            print(f"{source:28s} FAILED: {ex}")
            continue
        fetched = datetime.now(timezone.utc)
        total_seen += len(parsed.entries)
        new = 0
        for e in parsed.entries:
            title = (e.get("title") or "").strip()
            if not title:
                continue
            link = e.get("link") or ""
            nid = hashlib.sha1((link or title).encode()).hexdigest()[:16]   # same id rule as the local collector
            if nid in seen_ids:
                continue
            seen_ids.add(nid)
            pub = _published(e)
            avail = max(pub, fetched) if pub else fetched
            new_rows.append({
                "id": nid, "source": source, "title": title, "summary": (e.get("summary") or "")[:1000],
                "url": link, "published_at": pub.strftime(FMT) if pub else None,
                "fetched_at": fetched.strftime(FMT), "available_at": avail.strftime(FMT),
            })
            new += 1
        print(f"{source:28s} seen={len(parsed.entries):3d} new={new:3d}")
        time.sleep(0.3)

    if new_rows:
        out = RAW / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
        with open(out, "a") as f:
            for r in new_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"TOTAL seen={total_seen} new={len(new_rows)} failed_feeds={len(failed)}")
    if total_seen == 0:      # every feed empty: probably blocked. Fail loudly so GitHub emails you.
        sys.exit("no entries from any feed")


if __name__ == "__main__":
    main()