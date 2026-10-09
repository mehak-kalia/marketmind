import sys, importlib

print("python", sys.version.split()[0])
for m in ["pandas", "numpy", "yaml", "requests", "feedparser", "yfinance", "pytest"]:
    try:
        importlib.import_module(m)
        print("ok     ", m)
    except ImportError:
        print("MISSING", m)