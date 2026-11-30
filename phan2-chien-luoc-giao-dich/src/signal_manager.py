
import pandas as pd

from src.strategies.ma_strategy import generate_ma_signals
from src.strategies.rsi_strategy import generate_rsi_signals


class SignalManager:
    """
    Quan ly va tao tin hieu giao dich tu MA va RSI.
    """

    def generate_signals(
        self,
        data: pd.DataFrame
    ) -> pd.DataFrame:

        if data.empty:
            raise ValueError("Du lieu dau vao dang rong.")

        required_columns = [
            "MA20",
            "MA50",
            "RSI"
        ]

        for column in required_columns:
            if column not in data.columns:
                raise ValueError(
                    f"Thieu cot du lieu: {column}"
                )

        result = data.copy()

        # Tao tin hieu MA
        result = generate_ma_signals(result)

        # Tao tin hieu RSI Cutler
        result = generate_rsi_signals(
            result,
            rsi_column="RSI"
        )

        return result
