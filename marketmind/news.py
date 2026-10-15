import calendar
import hashlib
from datetime import datetime, timezone
from urllib.parse import quote_plus

import feedparser
import pandas as pd
import re

from marketmind.db import connect

# General market feeds. Open each URL in a browser once to confirm it still returns XML.
FEEDS = {
    "et_markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "livemint_markets": "https://www.livemint.com/rss/markets",
    "gnews_market": "https://news.google.com/rss/search?q=Nifty+OR+Sensex+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
}

FMT = "%Y-%m-%dT%H:%M:%SZ"  # one fixed UTC format, so string comparison == time comparison


def clean_name(n: str) -> str:
    n = re.sub(r"\b(Ltd\.?|Limited)\b", "", n, flags=re.I)
    return re.sub(r"\s+", " ", n).strip(" .,")


def company_feed(name: str) -> str:
    q = quote_plus(f'"{clean_name(name)}" when:2d')
    return f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"

def _published(entry):
    t = entry.get("published_parsed") or entry.get("updated_parsed")
    if not t:
        return None
    return datetime.fromtimestamp(calendar.timegm(t), tz=timezone.utc)


def ingest_feed(conn, source: str, url: str) -> tuple[int, int]:
    """Returns (entries_seen, new_rows)."""
    parsed = feedparser.parse(url, agent="Mozilla/5.0")
    fetched = datetime.now(timezone.utc)
    new = 0
    for e in parsed.entries:
        title = (e.get("title") or "").strip()
        if not title:
            continue
        link = e.get("link") or ""
        nid = hashlib.sha1((link or title).encode()).hexdigest()[:16]
        pub = _published(e)
        # Point-in-time rule: never earlier than when WE saw it, never earlier than its stamp.
        avail = max(pub, fetched) if pub else fetched
        cur = conn.execute(
            "INSERT OR IGNORE INTO news (id, source, title, summary, url, published_at, fetched_at, available_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (nid, source, title, (e.get("summary") or "")[:1000], link,
             pub.strftime(FMT) if pub else None, fetched.strftime(FMT), avail.strftime(FMT)),
        )
        new += cur.rowcount
    conn.commit()
    return len(parsed.entries), new


def run(with_companies: bool = False):
    conn = connect()
    feeds = dict(FEEDS)
    if with_companies:
        uni = pd.read_csv("data/nifty50.csv")
        for _, r in uni.iterrows():
            feeds[f"gnews_{r['symbol']}"] = company_feed(r["name"])
    for source, url in feeds.items():
        try:
            seen, new = ingest_feed(conn, source, url)
            print(f"{source:28s} seen={seen:3d} new={new:3d}")
        except Exception as ex:  # one dead feed must not stop the rest
            print(f"{source:28s} FAILED: {ex}")
    total = conn.execute("SELECT COUNT(*) FROM news").fetchone()[0]
    print(f"total articles in db: {total}")