"""Start the MarketMind web app.

  python -m scripts.serve                 http://127.0.0.1:8000
  python -m scripts.serve --port 8123 --no-browser
"""
import argparse
import threading
import webbrowser

import uvicorn

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--no-browser", action="store_true")
a = ap.parse_args()

if not a.no_browser:
    threading.Timer(1.2, lambda: webbrowser.open(f"http://{a.host}:{a.port}")).start()
uvicorn.run("webapp.server:app", host=a.host, port=a.port, log_level="warning")
