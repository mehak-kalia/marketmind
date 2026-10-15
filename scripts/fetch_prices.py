import time

import pandas as pd

from marketmind.prices import download_symbol

uni = pd.read_csv("data/nifty50.csv")
failed = []

for _, row in uni.iterrows():
    try:
        df = download_symbol(row["symbol"], row["yf_symbol"])
        print(f"{row['symbol']:12s} {len(df):5d} rows  {df.index.min().date()} -> {df.index.max().date()}")
    except Exception as e:
        failed.append(row["symbol"])
        print(f"{row['symbol']:12s} FAILED: {str(e)[:70]}")
    time.sleep(0.5)                                     # be polite to Yahoo

print(f"\nDone. {len(uni) - len(failed)} ok, {len(failed)} failed: {failed}")