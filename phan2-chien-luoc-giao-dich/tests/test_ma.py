
import sys
from pathlib import Path
import pandas as pd

# Them thu muc goc cua project vao Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.indicators.ma import calculate_ma

# Doc du lieu
data = pd.read_csv(BASE_DIR / "data" / "raw" / "AAPL.csv")

# Tinh MA20 va MA50
result = calculate_ma(data)

# Hien thi 5 dong cuoi
print("===== KET QUA KIEM TRA MA =====")
print(result[["Date", "Close", "MA20", "MA50"]].tail())

# Kiem tra so gia tri MA
print("\nSo gia tri MA20:", result["MA20"].count())
print("So gia tri MA50:", result["MA50"].count())
