import os
import pandas as pd
from alpaca_trade_api.rest import REST, TimeFrame
from dotenv import load_dotenv
load_dotenv()

api = REST(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_API_SECRET"),
    base_url="https://paper-api.alpaca.markets",
)

SYMBOLS = ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]
START, END = "2019-01-01", "2026-11-15"

os.makedirs("data", exist_ok=True)
for sym in SYMBOLS:
    for adj in ["raw", "split", "all"]:
        df = api.get_bars(
            sym, TimeFrame.Day,
            start=START, end=END,
            adjustment=adj,
            feed="sip",      
        ).df
        df.to_parquet(f"data/{sym}_{adj}.parquet")
        print(sym, adj, len(df), df.index.min(), df.index.max())