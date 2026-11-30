
import pandas as pd
from typing import List

from src.trading_signal import TradingSignal
from src.strategies.trading_strategy import TradingStrategy


class RSIStrategy(TradingStrategy):
    """
    Chien luoc giao dich dua tren chi bao RSI.
    """

    def __init__(
        self,
        quantity: int = 1,
        rsi_column: str = "RSI"
    ):
        self.quantity = quantity
        self.rsi_column = rsi_column

    def generate_signals(
        self,
        data: pd.DataFrame,
        symbol: str
    ) -> List[TradingSignal]:

        required_columns = ["Timestamp", "Close", self.rsi_column]

        for column in required_columns:
            if column not in data.columns:
                raise ValueError(f"Thieu cot du lieu: {column}")

        signals = []

        for _, row in data.iterrows():

            rsi_value = row[self.rsi_column]

            if pd.isna(rsi_value):
                continue

            if rsi_value < 30:
                action = "BUY"

            elif rsi_value > 70:
                action = "SELL"

            else:
                continue

            if pd.isna(row["Close"]) or pd.isna(row["Timestamp"]):
                continue

            signal = TradingSignal(
                symbol=symbol,
                action=action,
                price=float(row["Close"]),
                quantity=self.quantity,
                timestamp=(
                    row["Timestamp"].to_pydatetime()
                    if isinstance(row["Timestamp"], pd.Timestamp)
                    else row["Timestamp"]
                ),
                confidence=None
            )

            signals.append(signal)

        return signals


# Giu lai ham cu de khong anh huong cac chuong trinh kiem dinh.

def generate_rsi_signals(
    data: pd.DataFrame,
    rsi_column: str = "RSI_Cutler"
) -> pd.DataFrame:

    data = data.copy()
    data["RSI_Signal"] = "HOLD"

    buy_condition = data[rsi_column] < 30
    sell_condition = data[rsi_column] > 70

    data.loc[buy_condition, "RSI_Signal"] = "BUY"
    data.loc[sell_condition, "RSI_Signal"] = "SELL"

    return data
