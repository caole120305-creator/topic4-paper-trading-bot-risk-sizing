from dataclasses import dataclass
from typing import List, Optional


@dataclass
class TradingConfig:
    symbols: Optional[List[str]] = None

    # Ty le rui ro moi giao dich: 2%
    risk_per_trade: float = 0.02

    # Gioi han kich thuoc vi the
    # Chua dat gia tri mac dinh vi bai bao chua neu cu the
    max_position_size: Optional[float] = None

    # Nguong confidence toi thieu
    confidence_threshold: float = 0.5

    # Von ban dau
    initial_capital: float = 10000.0