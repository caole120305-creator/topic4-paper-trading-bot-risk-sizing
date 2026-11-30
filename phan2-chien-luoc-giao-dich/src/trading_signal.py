
from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class TradingSignal:
    """
    Dai dien cho mot tin hieu giao dich.
    """

    symbol: str
    action: str
    price: float
    quantity: int
    timestamp: datetime
    confidence: Optional[float] = None
