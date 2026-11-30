import sys; sys.path.append("src")
import pandas as pd
from backtest_engine import ma_cross_signals

for sym in ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]:
    spl = pd.read_parquet(f"data/{sym}_split.parquet")["close"]
    allx = pd.read_parquet(f"data/{sym}_all.parquet")["close"]
    for s, l in [(20, 50), (50, 200)]:
        a = ma_cross_signals(spl, s, l).loc["2020":]
        b = ma_cross_signals(allx, s, l).loc["2020":]
        print(sym, f"MA{s}/{l}", "split vs all:", int((a != b).sum()))