
from pathlib import Path
import sys

import pandas as pd

# Dua thu muc goc project vao Python path
BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from src.indicator_manager import IndicatorManager
from src.signal_manager import SignalManager
from src.strategy_manager import StrategyManager


def main():

    print("===== BAT DAU KIEM DINH CHIEN LUOC =====")

    # 1. Doc du lieu AAPL tu file CSV goc
    data_path = BASE_DIR / "data" / "raw" / "AAPL.csv"

    if not data_path.exists():
        print(f"KHONG TIM THAY FILE: {data_path}")
        return

    df = pd.read_csv(data_path)

    if df.empty:
        print("KHONG CO DU LIEU!")
        return

    # 2. Chuan hoa ten cot
    df.columns = [
        str(column).capitalize()
        for column in df.columns
    ]

    # Chuan hoa cot thoi gian
    if "Date" in df.columns and "Timestamp" not in df.columns:
        df = df.rename(columns={"Date": "Timestamp"})

    if "Timestamp" not in df.columns:
        print("KHONG TIM THAY COT Timestamp HOAC Date!")
        print("Cac cot hien co:", df.columns.tolist())
        return

    # Kiem tra cac cot OHLCV
    required_columns = [
        "Timestamp",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        print("THIEU CAC COT:", missing_columns)
        return

    df = df[required_columns].copy()

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        utc=True
    )

    df = df.sort_values("Timestamp")
    df = df.drop_duplicates(subset=["Timestamp"])
    df = df.reset_index(drop=True)

    print("\n===== THONG TIN DU LIEU =====")
    print("So phien:", len(df))
    print("Ngay bat dau:", df["Timestamp"].min())
    print("Ngay ket thuc:", df["Timestamp"].max())

    # 3. Tinh cac chi bao MA va RSI
    im = IndicatorManager()
    indicators = im.calculate_indicators(df)

    # 4. Tao tin hieu MA va RSI
    sm = SignalManager()
    signals = sm.generate_signals(indicators)

    # 5. Ket hop tin hieu theo co che hien tai
    stm = StrategyManager()
    result = stm.combine_signals(signals)

    # 6. Tao tin hieu AND-state
    result["AND_State_Signal"] = "HOLD"

    and_buy = (
        (result["MA20"] > result["MA50"]) &
        (result["RSI"] < 30)
    )

    and_sell = (
        (result["MA20"] < result["MA50"]) &
        (result["RSI"] > 70)
    )

    result.loc[and_buy, "AND_State_Signal"] = "BUY"
    result.loc[and_sell, "AND_State_Signal"] = "SELL"

    # 7. Thong ke tin hieu
    columns = [
        "MA_Signal",
        "RSI_Signal",
        "OR_Signal",
        "AND_Signal",
        "AND_State_Signal"
    ]

    print("\n===== THONG KE TIN HIEU =====")

    for column in columns:
        print(f"\n{column}:")
        print(
            result[column]
            .value_counts()
            .reindex(["BUY", "SELL", "HOLD"], fill_value=0)
        )

    # 8. Kiem tra xung dot giua MA va RSI
    conflict = (
        ((result["MA_Signal"] == "BUY") &
         (result["RSI_Signal"] == "SELL")) |
        ((result["MA_Signal"] == "SELL") &
         (result["RSI_Signal"] == "BUY"))
    )

    print("\n===== KIEM TRA XUNG DOT =====")
    print("So phien MA va RSI xung dot:", int(conflict.sum()))

    if conflict.any():
        print(
            result.loc[
                conflict,
                [
                    "Timestamp",
                    "Close",
                    "MA_Signal",
                    "RSI_Signal"
                ]
            ].to_string(index=False)
        )

    # 9. Hien thi 10 phien gan nhat
    print("\n===== 10 PHIEN GAN NHAT =====")

    display_columns = [
        "Timestamp",
        "Close",
        "MA_Signal",
        "RSI_Signal",
        "OR_Signal",
        "AND_Signal",
        "AND_State_Signal"
    ]

    print(
        result[display_columns]
        .tail(10)
        .to_string(index=False)
    )

    print("\n===== KIEM DINH HOAN TAT =====")


if __name__ == "__main__":
    main()
