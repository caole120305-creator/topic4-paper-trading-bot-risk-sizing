
import sys
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.indicators.ma import calculate_ma
from src.indicators.rsi import calculate_cutler_rsi
from src.strategies.ma_strategy import generate_ma_signals
from src.strategies.rsi_strategy import generate_rsi_signals

# 1. Doc du lieu
data = pd.read_csv(BASE_DIR / "data" / "raw" / "AAPL.csv")

# 2. Tinh MA
data = calculate_ma(data)

# 3. Tinh RSI Cutler
data["RSI_Cutler"] = calculate_cutler_rsi(data, period=14)

# 4. Tao tin hieu MA
data = generate_ma_signals(data)

# 5. Tao tin hieu RSI
data = generate_rsi_signals(data, rsi_column="RSI_Cutler")

# 6. Thong ke tin hieu
print("===== KET QUA KIEM THU 2 CHIEN LUOC =====")

print("\nMA Strategy:")
print(data["MA_Signal"].value_counts())

print("\nRSI Strategy:")
print(data["RSI_Signal"].value_counts())

# 7. Hien thi 10 dong cuoi
print("\n===== 10 PHIEN CUOI =====")
print(data[
    ["Date", "Close", "MA20", "MA50",
     "RSI_Cutler", "MA_Signal", "RSI_Signal"]
].tail(10))
