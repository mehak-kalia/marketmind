"""Nightly refresh for a hosted copy: prices, news, tags, model reading, and fresh backtests for the track record.

  python -m scripts.nightly                    uses MM_MODEL (default api:gemini-3.1-flash-lite)
  python -m scripts.nightly --limit 300 --days 3

Run it from cron a little before the market opens (see deploy/crontab). Safe to run twice: model answers are cached.
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.environ.get("MM_MODEL", "api:" + os.environ.get("MM_LLM_MODEL", "gemini-3.1-flash-lite")))
ap.add_argument("--limit", type=int, default=int(os.environ.get("NIGHTLY_LIMIT", 300)), help="most new articles to read")
ap.add_argument("--days", type=int, default=3, help="only read articles from the last N days")
ap.add_argument("--sleep", type=float, default=float(os.environ.get("NIGHTLY_SLEEP", 4)), help="seconds between model calls")
ap.add_argument("--minutes", type=float, default=float(os.environ.get("NIGHTLY_MINUTES", 40)), help="stop reading after this long")
a = ap.parse_args()


def step(name, *args):
    print(f"\n== {name}", flush=True)
    code = subprocess.call([sys.executable, "-u", *args], cwd=str(ROOT))
    if code:
        print(f"!! {name} exited with {code}; carrying on", flush=True)


step("prices", "-m", "scripts.fetch_prices")        # download all 50 stocks, about 1 minute
step("news", "-m", "scripts.import_news", "--no-pull")   # the host (cron) already ran git pull for the hourly commits
step("tags", "-m", "scripts.tag_news")

from marketmind import services as S                        # noqa: E402

print(f"\n== reading up to {a.limit} articles with {a.model} (at most {a.minutes} min)", flush=True)
since = str(date.today() - timedelta(days=a.days))
j = S.extract_with_budget("real", a.model, a.limit, a.sleep, since, budget_s=a.minutes * 60,
                          log=lambda m: print(m, flush=True), poll=30)
print("   result:", {k: j.get(k) for k in ("state", "done", "grounded", "fabricated", "empty", "failed", "error", "stopped_because")}, flush=True)

print("\n== backtests for the track record", flush=True)
for strat in ("price_trend", "grounded_agent", "hybrid_news_price"):
    try:
        r = S.run_backtest("real", strat, a.model, {})
        print(f"   {strat}: {r['metrics'].get('n_trades')} trades", flush=True)
    except Exception as ex:
        print(f"   {strat}: skipped ({type(ex).__name__}: {str(ex)[:100]})", flush=True)
print("\ndone", flush=True)