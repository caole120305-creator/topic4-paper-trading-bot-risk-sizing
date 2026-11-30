import sys
sys.path.append("src")
import pandas as pd
from backtest_engine import ma_cross_signals

print("=== PHAN 5A: RAW VS ALL ===")
for sym in ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]:
    raw = pd.read_parquet(f"data/{sym}_raw.parquet")["close"]
    allx = pd.read_parquet(f"data/{sym}_all.parquet")["close"]
    for s, l in [(20, 50), (50, 200)]:
        a = ma_cross_signals(raw, s, l).loc["2020":]
        b = ma_cross_signals(allx, s, l).loc["2020":]
        print(sym, f"MA{s}/{l}", "ngày tín hiệu khác nhau (raw vs all):", int((a != b).sum()))

print("\n=== PHAN 5B: GIOI HAN DAYS=100 ===")
df = pd.read_parquet("data/AAPL_raw.parquet")
end = pd.Timestamp("2026-11-13", tz="UTC")
w = df.loc[end - pd.Timedelta(days=100): end]
n = len(w)
print("Số phiên trong 100 ngày lịch:", n)
print("Số giá trị MA20 hợp lệ:", max(0, n - 20 + 1))
print("Số giá trị MA50 hợp lệ:", max(0, n - 50 + 1))
print("Số giá trị MA200 hợp lệ:", max(0, n - 200 + 1))