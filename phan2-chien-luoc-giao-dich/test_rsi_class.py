
import pandas as pd

from src.strategies.rsi_strategy import RSIStrategy
from src.strategies.trading_strategy import TradingStrategy

data = pd.DataFrame({
    "Timestamp": pd.date_range("2026-01-01", periods=5),
    "Close": [100, 105, 110, 108, 103],
    "RSI": [25, 45, 75, 50, 20]
})

strategy = RSIStrategy()

signals = strategy.generate_signals(data, "AAPL")

print(
    "Co ke thua TradingStrategy:",
    isinstance(strategy, TradingStrategy)
)

print("\nDanh sach tin hieu:")

for signal in signals:
    print(signal)
