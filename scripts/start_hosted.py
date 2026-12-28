"""Start command for a hosted copy (Render, a VM, anything that sets $PORT).

If BUNDLE_REPO is set, it first downloads the latest data bundle the nightly job published, because most free
hosts wipe the disk whenever the app sleeps or redeploys.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

repo = os.environ.get("BUNDLE_REPO", "")
if repo and not (ROOT / "data" / "marketmind.db").exists():
    from scripts import bundle
    try:
        bundle.fetch(repo, os.environ.get("BUNDLE_TAG", "data"), os.environ.get("BUNDLE_SITE_NAME", "bundle-site.tar.gz"))
    except Exception as ex:                                   # still start: the page explains what is missing
        print(f"could not fetch the data bundle: {type(ex).__name__}: {ex}", flush=True)

import uvicorn  # noqa: E402

uvicorn.run("webapp.server:app", host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), log_level="warning")
