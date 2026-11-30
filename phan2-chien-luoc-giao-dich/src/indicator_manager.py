
import pandas as pd

from src.indicators.ma import calculate_ma
from src.indicators.rsi import calculate_cutler_rsi


class IndicatorManager:
    """
    Quan ly va tinh toan cac chi bao ky thuat MA va RSI.
    """

    def calculate_indicators(
        self,
        data: pd.DataFrame
    ) -> pd.DataFrame:

        if data.empty:
            raise ValueError("Du lieu dau vao dang rong.")

        if "Close" not in data.columns:
            raise ValueError("Thieu cot Close trong du lieu.")

        result = data.copy()

        # Tinh MA20 va MA50
        result = calculate_ma(result)

        # Tinh Cutler RSI 14 phien
        result["RSI"] = calculate_cutler_rsi(
            result,
            period=14
        )

        return result
