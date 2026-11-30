
import pandas as pd
from typing import List

from src.trading_signal import TradingSignal
from src.strategies.trading_strategy import TradingStrategy


class MovingAverageCrossoverStrategy(TradingStrategy):
    """
    Chien luoc giao dich dua tren giao cat MA20 va MA50.
    """

    def __init__(self, quantity: int = 1):
        self.quantity = quantity

    def generate_signals(
        self,
        data: pd.DataFrame,
        symbol: str
    ) -> List[TradingSignal]:

        required_columns = [
            "Timestamp",
            "Close",
            "MA20",
            "MA50"
        ]

        for column in required_columns:
            if column not in data.columns:
                raise ValueError(f"Thieu cot du lieu: {column}")

        signals = []

        buy_condition = (
            (data["MA20"] > data["MA50"]) &
            (data["MA20"].shift(1) <= data["MA50"].shift(1))
        )

        sell_condition = (
            (data["MA20"] < data["MA50"]) &
            (data["MA20"].shift(1) >= data["MA50"].shift(1))
        )

        for index, row in data.iterrows():

            if buy_condition.loc[index]:
                action = "BUY"
                confidence = 0.7

            elif sell_condition.loc[index]:
                action = "SELL"
                confidence = None

            else:
                continue

            if pd.isna(row["Close"]) or pd.isna(row["Timestamp"]):
                continue

            signal = TradingSignal(
                symbol=symbol,
                action=action,
                price=float(row["Close"]),
                quantity=self.quantity,
                timestamp=row["Timestamp"].to_pydatetime()
                if isinstance(row["Timestamp"], pd.Timestamp)
                else row["Timestamp"],
                confidence=confidence
            )

            signals.append(signal)

        return signals


# Giu lai ham cu de cac chuong trinh kiem dinh
# MA/RSI hien tai khong bi anh huong.

def generate_ma_signals(data: pd.DataFrame) -> pd.DataFrame:

    data = data.copy()

    data["MA_Signal"] = "HOLD"
    data["MA_Confidence"] = None

    buy_condition = (
        (data["MA20"] > data["MA50"]) &
        (data["MA20"].shift(1) <= data["MA50"].shift(1))
    )

    sell_condition = (
        (data["MA20"] < data["MA50"]) &
        (data["MA20"].shift(1) >= data["MA50"].shift(1))
    )

    data.loc[buy_condition, "MA_Signal"] = "BUY"
    data.loc[buy_condition, "MA_Confidence"] = 0.7

    data.loc[sell_condition, "MA_Signal"] = "SELL"

    return data
