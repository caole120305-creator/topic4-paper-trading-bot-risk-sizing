
import pandas as pd

from src.strategy_manager import StrategyManager
from src.strategies.ma_strategy import MovingAverageCrossoverStrategy
from src.strategies.rsi_strategy import RSIStrategy

# Tao du lieu kiem tra
data = pd.DataFrame({
    "Timestamp": pd.date_range("2026-01-01", periods=5),
    "Close": [100, 105, 110, 108, 103],
    "MA20": [9, 11, 12, 9, 8],
    "MA50": [10, 10, 11, 10, 9],
    "RSI": [25, 45, 75, 50, 20]
})

# Khoi tao StrategyManager
manager = StrategyManager()

# Dang ky hai chien luoc
manager.register_strategy(
    "MA",
    MovingAverageCrossoverStrategy()
)

manager.register_strategy(
    "RSI",
    RSIStrategy()
)

# Tao tin hieu
results = manager.generate_all_signals(data, "AAPL")

print("===== KIEM TRA STRATEGY MANAGER =====")

for name, signals in results.items():
    print(f"\n{name} Strategy:")

    for signal in signals:
        print(signal)

print("\nSo chien luoc da dang ky:", len(manager.strategies))
