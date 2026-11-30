import pandas as pd

SYMBOLS = ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]

for sym in SYMBOLS:
    raw = pd.read_parquet(f"data/{sym}_raw.parquet")
    spl = pd.read_parquet(f"data/{sym}_split.parquet")
    allx = pd.read_parquet(f"data/{sym}_all.parquet")

    # Tỷ lệ giá raw / giá đã điều chỉnh split
    ratio = (raw["close"] / spl["close"]).round(4)

    # Tính mức thay đổi tương đối giữa hai phiên liên tiếp
    rel = ratio.pct_change().abs()

    # Chỉ giữ các bước nhảy lớn hơn 10%
    change = ratio[rel > 0.10]

    print(f"\n=== {sym} ===")
    print("Số dòng:", len(raw), len(spl), len(allx))
    print("Tỷ lệ raw/split đầu kỳ:", ratio.iloc[0], "| cuối kỳ:", ratio.iloc[-1])
    print("Các ngày phát hiện split:")
    print(change if len(change) else "  (không có)")