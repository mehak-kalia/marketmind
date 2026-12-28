"""Move the project's data between machines through a GitHub Release (private repos work too).

  python -m scripts.bundle pack full  out.tar.gz        everything: all news, all model answers, prices, saved runs
  python -m scripts.bundle pack site  out.tar.gz [days] small copy for a 512 MB web server: recent news only
  python -m scripts.bundle fetch  REPO TAG NAME         download a release asset and unpack it here (needs GITHUB_TOKEN)
  python -m scripts.bundle unpack file.tar.gz

The database is copied with SQLite's own backup, so the copy is consistent even if the app is running.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "marketmind.db"
KEEP = ["data/nifty50.csv", "data/ind_nifty50list.csv"]


def _backup(dst: Path):
    src = sqlite3.connect(DB)
    out = sqlite3.connect(dst)
    src.backup(out)
    src.close()
    return out


def _slim(conn: sqlite3.Connection, days: int):
    """Keep only articles from the last N days (by availability), with their tags and model answers."""
    cut = conn.execute("SELECT datetime(max(available_at), ?) FROM news", (f"-{int(days)} days",)).fetchone()[0]
    if cut is None:
        return
    conn.execute("DELETE FROM news WHERE available_at < ?", (cut,))
    conn.execute("DELETE FROM news_entities WHERE news_id NOT IN (SELECT id FROM news)")
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='llm_events'").fetchone():
        conn.execute("DELETE FROM llm_events WHERE news_id NOT IN (SELECT id FROM news)")
    conn.commit()
    conn.execute("VACUUM")


def pack(kind: str, out: str, days: int = 75):
    out = Path(out).resolve()
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "marketmind.db"
        if DB.exists():
            c = _backup(db)
            if kind == "site":
                _slim(c, days)
            c.close()
        with tarfile.open(out, "w:gz") as tar:
            if db.exists():
                tar.add(db, arcname="data/marketmind.db")
            for k in KEEP:
                if (ROOT / k).exists():
                    tar.add(ROOT / k, arcname=k)
            for folder in ("data/prices", "results"):
                if (ROOT / folder).exists():
                    tar.add(ROOT / folder, arcname=folder, filter=lambda t: None if t.name.endswith(".DS_Store") else t)
    print(f"packed {kind}: {out.stat().st_size / 1e6:.1f} MB -> {out}")


def unpack(path: str):
    with tarfile.open(path, "r:gz") as tar:
        for m in tar.getmembers():                        # refuse anything that would land outside this folder
            if m.name.startswith(("/", "..")) or ".." in Path(m.name).parts:
                raise SystemExit(f"unsafe path in bundle: {m.name}")
        tar.extractall(ROOT)
    print("unpacked into", ROOT)


def fetch(repo: str, tag: str, name: str) -> bool:
    import requests
    token = os.environ.get("GITHUB_TOKEN", "")
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"} if token else {}
    r = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=h, timeout=30)
    if r.status_code == 404:
        print(f"no release '{tag}' yet")
        return False
    r.raise_for_status()
    asset = next((a for a in r.json().get("assets", []) if a["name"] == name), None)
    if not asset:
        print(f"release '{tag}' has no asset {name}")
        return False
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / name
        with requests.get(asset["url"], headers={**h, "Accept": "application/octet-stream"}, stream=True, timeout=120) as d:
            d.raise_for_status()
            with open(f, "wb") as fh:
                shutil.copyfileobj(d.raw, fh)
        print(f"downloaded {name}: {f.stat().st_size / 1e6:.1f} MB")
        unpack(str(f))
    return True


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["pack"]:
        pack(a[1], a[2], int(a[3]) if len(a) > 3 else 75)
    elif a[:1] == ["unpack"]:
        unpack(a[1])
    elif a[:1] == ["fetch"]:
        sys.exit(0 if fetch(a[1], a[2], a[3]) else 1)
    else:
        print(__doc__)
