import argparse
from marketmind.news import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--companies", action="store_true", help="also query Google News per Nifty 50 company")
    run(ap.parse_args().companies)