
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed, Adjustment


# ==========================================
# 1. CAU HINH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

ENV_PATH = BASE_DIR / ".env"
load_dotenv(ENV_PATH)

SYMBOLS = ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]

# Lay tu 2019 de co du lieu khoi dong MA/RSI
START_DATE = "2019-01-01"

# Ngay ket thuc khong bao gom
END_DATE = "2026-11-17"


# ==========================================
# 2. KHOI TAO ALPACA CLIENT
# ==========================================

API_KEY = os.getenv("APCA_API_KEY_ID")
SECRET_KEY = os.getenv("APCA_API_SECRET_KEY")

if not API_KEY or not SECRET_KEY:
    raise ValueError(
        "THIEU APCA_API_KEY_ID HOAC APCA_API_SECRET_KEY "
        "TRONG FILE .env"
    )

client = StockHistoricalDataClient(
    api_key=API_KEY,
    secret_key=SECRET_KEY
)


# ==========================================
# 3. HAM TAI DU LIEU
# ==========================================

def download_stock_data(symbol):

    print(f"\nDANG TAI {symbol} TU ALPACA IEX...")

    try:
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Day,
            start=pd.Timestamp(START_DATE, tz="UTC"),
            end=pd.Timestamp(END_DATE, tz="UTC"),
            adjustment=Adjustment.ALL,
            feed=DataFeed.IEX
        )

        bars = client.get_stock_bars(request)

        data = bars.df

        if data.empty:
            print(f"KHONG CO DU LIEU CHO {symbol}")
            return False

        # Dua timestamp tu index ve cot
        data = data.reset_index()

        # Chuan hoa ten cot
        data.columns = [
            str(column).lower()
            for column in data.columns
        ]

        # Chuyen timestamp thanh Date
        data["Date"] = (
            pd.to_datetime(data["timestamp"], utc=True)
            .dt.strftime("%Y-%m-%d")
        )

        # Chon dung cac cot can thiet
        data = data[
            ["Date", "close", "high", "low", "open", "volume"]
        ]

        # Chuan hoa ten cot theo project
        data.columns = [
            "Date",
            "Close",
            "High",
            "Low",
            "Open",
            "Volume"
        ]

        data = data.sort_values("Date")
        data = data.drop_duplicates(subset=["Date"])

        if data.empty:
            print(f"DU LIEU {symbol} KHONG HOP LE")
            return False

        # Luu CSV
        output_file = DATA_DIR / f"{symbol}.csv"

        data.to_csv(
            output_file,
            index=False,
            encoding="utf-8"
        )

        print(f"TAI THANH CONG: {symbol}")
        print(f"So dong: {len(data)}")
        print(f"Tu ngay: {data['Date'].min()}")
        print(f"Den ngay: {data['Date'].max()}")
        print(f"File: {output_file}")

        return True

    except Exception as error:
        print(f"LOI KHI TAI {symbol}: {error}")
        return False


# ==========================================
# 4. HAM MAIN
# ==========================================

def main():

    print("=" * 55)
    print("TAI DU LIEU CO PHIEU TU ALPACA - IEX")
    print("=" * 55)

    success = []
    failed = []

    for symbol in SYMBOLS:

        result = download_stock_data(symbol)

        if result:
            success.append(symbol)
        else:
            failed.append(symbol)

    print("\n" + "=" * 55)
    print("KET QUA TAI DU LIEU")
    print("=" * 55)

    print("Thanh cong:", success)
    print("That bai:", failed)

    print("\nTHU MUC DU LIEU:", DATA_DIR)


if __name__ == "__main__":
    main()
