import pandas as pd

raw = pd.read_csv("data/ind_nifty50list.csv")
raw.columns = [c.strip() for c in raw.columns]
out = pd.DataFrame({
    "symbol": raw["Symbol"].str.strip(),
    "yf_symbol": raw["Symbol"].str.strip() + ".NS",
    "name": raw["Company Name"].str.strip(),
    "sector": raw["Industry"].str.strip(),
})
out.to_csv("data/nifty50.csv", index=False)
print(len(out), "symbols")
print(out.head())