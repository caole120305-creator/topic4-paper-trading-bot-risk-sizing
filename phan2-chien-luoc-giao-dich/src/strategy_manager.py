
import pandas as pd
from typing import Dict, List

from src.strategies.trading_strategy import TradingStrategy
from src.trading_signal import TradingSignal


class StrategyManager:
    """
    Quan ly cac chien luoc giao dich MA va RSI.
    Ho tro dang ky chien luoc, tao tin hieu
    va ket hop tin hieu theo OR/AND.
    """

    def __init__(self):
        self.strategies: Dict[str, TradingStrategy] = {}

    # 1. Dang ky chien luoc
    def register_strategy(
        self,
        name: str,
        strategy: TradingStrategy
    ):
        if not isinstance(strategy, TradingStrategy):
            raise TypeError(
                "Chien luoc phai ke thua TradingStrategy."
            )

        self.strategies[name] = strategy

    # 2. Tao tin hieu tu cac chien luoc da dang ky
    def generate_all_signals(
        self,
        data: pd.DataFrame,
        symbol: str
    ) -> Dict[str, List[TradingSignal]]:

        if data.empty:
            raise ValueError("Du lieu dau vao dang rong.")

        if not self.strategies:
            raise ValueError("Chua co chien luoc nao duoc dang ky.")

        results = {}

        for name, strategy in self.strategies.items():
            results[name] = strategy.generate_signals(
                data,
                symbol
            )

        return results

    # 3. Ket hop tin hieu theo OR va AND
    def combine_signals(
        self,
        data: pd.DataFrame
    ) -> pd.DataFrame:

        required_columns = [
            "MA_Signal",
            "RSI_Signal"
        ]

        if data.empty:
            raise ValueError("Du lieu dau vao dang rong.")

        for column in required_columns:
            if column not in data.columns:
                raise ValueError(f"Thieu cot du lieu: {column}")

        result = data.copy()

        result["MA_Only_Signal"] = result["MA_Signal"]
        result["RSI_Only_Signal"] = result["RSI_Signal"]

        # OR strategy
        ma = result["MA_Signal"]
        rsi = result["RSI_Signal"]

        or_buy = (
            ((ma == "BUY") & (rsi != "SELL")) |
            ((rsi == "BUY") & (ma != "SELL"))
        )

        or_sell = (
            ((ma == "SELL") & (rsi != "BUY")) |
            ((rsi == "SELL") & (ma != "BUY"))
        )

        result["OR_Signal"] = "HOLD"
        result.loc[or_buy, "OR_Signal"] = "BUY"
        result.loc[or_sell, "OR_Signal"] = "SELL"

        # AND strategy
        result["AND_Signal"] = "HOLD"

        and_buy = (
            (ma == "BUY") & (rsi == "BUY")
        )

        and_sell = (
            (ma == "SELL") & (rsi == "SELL")
        )

        result.loc[and_buy, "AND_Signal"] = "BUY"
        result.loc[and_sell, "AND_Signal"] = "SELL"

        return result
