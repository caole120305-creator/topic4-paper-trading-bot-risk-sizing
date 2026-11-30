import sys; sys.path.append("src")
import pandas as pd
from backtest_engine import BacktestEngine, ma_cross_signals, buy_and_hold

SYMBOLS = ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]
PERIODS = {"Train": ("2020-01-01", "2022-12-31"), "Test": ("2023-01-01", "2026-11-15")}
PAIRS = [(20, 50), (50, 200)]

rows = []
for sym in SYMBOLS:
    data = {a: pd.read_parquet(f"data/{sym}_{a}.parquet") for a in ("raw", "split", "all")}
    for (s, l) in PAIRS:
        sigs = {a: ma_cross_signals(d["close"], s, l) for a, d in data.items()}
        for pname, (st, en) in PERIODS.items():
            for a in ("raw", "split", "all"):
                r = BacktestEngine(data[a], sigs[a], start=st, end=en).run()
                rows.append({"Symbol": sym, "MA": f"{s}/{l}", "Period": pname,
                             "Adj": a, **r})
            bh = buy_and_hold(data["all"], start=st, end=en)
            rows.append({"Symbol": sym, "MA": f"{s}/{l}", "Period": pname,
                         "Adj": "B&H(all)", **bh})

res = pd.DataFrame(rows)
res.to_csv("notebooks/h1_results.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(res[res.Period == "Test"].to_string(index=False))

# Số tín hiệu khác nhau giữa raw và split / all (toàn bộ 2020-2026)
print("\n=== Số tín hiệu sai lệch so với 'split' ===")
for sym in SYMBOLS:
    raw = pd.read_parquet(f"data/{sym}_raw.parquet")["close"]
    spl = pd.read_parquet(f"data/{sym}_split.parquet")["close"]
    for (s, l) in PAIRS:
        a, b = ma_cross_signals(raw, s, l), ma_cross_signals(spl, s, l)
        print(f"{sym} MA{s}/{l}: raw={int((a!=0).sum())} tín hiệu, split={int((b!=0).sum())}, "
              f"ngày khác nhau={int((a!=b).sum())}")