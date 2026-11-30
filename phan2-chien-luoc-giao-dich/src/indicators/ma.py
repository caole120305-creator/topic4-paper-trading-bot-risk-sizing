
import pandas as pd


def calculate_ma(data: pd.DataFrame) -> pd.DataFrame:
    """
    Tinh Moving Average voi 2 chu ky:
    - MA20: Trung binh gia dong cua 20 phien
    - MA50: Trung binh gia dong cua 50 phien
    """

    data = data.copy()

    data["MA20"] = data["Close"].rolling(window=20).mean()
    data["MA50"] = data["Close"].rolling(window=50).mean()

    return data
