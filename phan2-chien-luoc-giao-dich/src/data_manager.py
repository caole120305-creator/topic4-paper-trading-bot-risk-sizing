
from datetime import datetime, timedelta, timezone

import pandas as pd

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from src.alpaca_client import AlpacaClient


class DataManager:
    """
    Quan ly va lay du lieu thi truong tu Alpaca.
    """

    def __init__(self):

        # Lay API credentials tu AlpacaClient
        self.alpaca = AlpacaClient()

        self.data_client = StockHistoricalDataClient(
            api_key=self.alpaca.api_key,
            secret_key=self.alpaca.secret_key
        )

    def get_historical_data(
        self,
        symbol: str = "AAPL",
        days: int = 30,
        timeframe: TimeFrame = TimeFrame.Day
    ) -> pd.DataFrame:
        """
        Lay du lieu OHLCV tu Alpaca.
        """

        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days)

        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=timeframe,
            start=start,
            end=end,
            feed=DataFeed.IEX
        )

        bars = self.data_client.get_stock_bars(request)

        data = bars.df

        if data.empty:
            return pd.DataFrame()

        # Chuyen MultiIndex thanh DataFrame thong thuong
        if isinstance(data.index, pd.MultiIndex):
            data = data.xs(symbol, level="symbol")

        data = data.reset_index()

        # Chuan hoa ten cot
        data.columns = [
            str(column).capitalize()
            for column in data.columns
        ]

        # Sap xep theo thoi gian
        data = data.sort_values("Timestamp")
        data = data.reset_index(drop=True)

        # Chuan hoa cac cot can thiet
        required_columns = [
            "Timestamp",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]

        data = data[required_columns]

        return data

    def get_latest_price(self, symbol: str = "AAPL") -> float:
        """
        Lay gia dong cua gan nhat trong du lieu tra ve.
        """

        data = self.get_historical_data(
            symbol=symbol,
            days=5,
            timeframe=TimeFrame.Day
        )

        if data.empty:
            raise ValueError(
                f"Khong co du lieu cho ma {symbol}"
            )

        return float(data.iloc[-1]["Close"])
