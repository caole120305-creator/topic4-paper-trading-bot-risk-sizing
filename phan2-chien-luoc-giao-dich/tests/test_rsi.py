
import sys
from pathlib import Path
import pandas as pd

# Them thu muc goc cua project vao Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.indicators.rsi import (
    calculate_cutler_rsi,
    calculate_wilder_rsi
)

# Doc du lieu AAPL
data = pd.read_csv(BASE_DIR / "data" / "raw" / "AAPL.csv")

# Tinh RSI
data["RSI_Cutler"] = calculate_cutler_rsi(data, period=14)
data["RSI_Wilder"] = calculate_wilder_rsi(data, period=14)

# Hien thi 10 phien cuoi
print("===== KET QUA KIEM TRA RSI =====")
print(data[["Date", "Close", "RSI_Cutler", "RSI_Wilder"]].tail(10))

# Dem so gia tri hop le
print("\nSo gia tri RSI Cutler:", data["RSI_Cutler"].count())
print("So gia tri RSI Wilder:", data["RSI_Wilder"].count())

# Dem tin hieu qua mua va qua ban
for column in ["RSI_Cutler", "RSI_Wilder"]:
    oversold = (data[column] < 30).sum()
    overbought = (data[column] > 70).sum()

    print(f"\n{column}:")
    print("RSI < 30:", oversold)
    print("RSI > 70:", overbought)
