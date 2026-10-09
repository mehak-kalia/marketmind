import sqlite3
from pathlib import Path

DB_PATH = Path("data/marketmind.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS news (
    id           TEXT PRIMARY KEY,   -- sha1 of the URL, so duplicates are ignored
    source       TEXT NOT NULL,
    title        TEXT NOT NULL,
    summary      TEXT,
    url          TEXT,
    published_at TEXT,               -- UTC ISO8601, as the feed claims
    fetched_at   TEXT NOT NULL,      -- UTC ISO8601, when YOU first saw it
    available_at TEXT NOT NULL       -- earliest moment a strategy may use it
);
CREATE INDEX IF NOT EXISTS idx_news_available ON news(available_at);

CREATE TABLE IF NOT EXISTS news_entities (
    news_id TEXT NOT NULL,
    symbol  TEXT NOT NULL,
    PRIMARY KEY (news_id, symbol)
);
"""

def connect(path=DB_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn

if __name__ == "__main__":
    conn = connect()
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    print("tables:", tables)