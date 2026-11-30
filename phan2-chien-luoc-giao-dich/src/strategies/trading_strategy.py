
from abc import ABC, abstractmethod
from typing import List

import pandas as pd

from src.trading_signal import TradingSignal


class TradingStrategy(ABC):
    """
    Lop co so truu tuong cho cac chien luoc giao dich.
    """

    @abstractmethod
    def generate_signals(
        self,
        data: pd.DataFrame,
        symbol: str
    ) -> List[TradingSignal]:
        """
        Tao danh sach tin hieu giao dich tu du lieu thi truong.

        Cac chien luoc con phai tu trien khai phuong thuc nay.
        """
        pass
