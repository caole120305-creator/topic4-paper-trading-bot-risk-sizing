
import pandas as pd

from src.strategies.ma_strategy import MovingAverageCrossoverStrategy
from src.strategies.trading_strategy import TradingStrategy

data = pd.DataFrame({
    "Timestamp": pd.date_range("2026-01-01", periods=5),
    "Close": [100, 105, 110, 108, 103],
    "MA20": [9, 11, 12, 9, 8],
    "MA50": [10, 10, 11, 10, 9]
})

strategy = MovingAverageCrossoverStrategy()

signals = strategy.generate_signals(data, "AAPL")

print("Co ke thua TradingStrategy:",
      isinstance(strategy, TradingStrategy))

print("\nDanh sach tin hieu:")

for signal in signals:
    print(signal)
