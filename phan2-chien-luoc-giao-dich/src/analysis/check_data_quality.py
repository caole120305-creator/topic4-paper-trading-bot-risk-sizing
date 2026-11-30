
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "raw"

SYMBOLS = ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]

REQUIRED_COLUMNS = [
    "Date", "Close", "High", "Low", "Open", "Volume"
]


def check_stock(symbol):
    file_path = DATA_DIR / f"{symbol}.csv"

    print("\n" + "=" * 60)
    print(f"KIEM TRA DU LIEU: {symbol}")
    print("=" * 60)

    if not file_path.exists():
        print("KHONG TIM THAY FILE!")
        return

    df = pd.read_csv(file_path)

    print("So dong:", len(df))
    print("Cac cot:", list(df.columns))

    # Kiem tra cot
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        print("THIEU COT:", missing_columns)
        return

    # Kiem tra ngay
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    print("Ngay bat dau:", df["Date"].min())
    print("Ngay ket thuc:", df["Date"].max())

    print("Ngay bi thieu:", df["Date"].isna().sum())
    print("Ngay trung lap:", df["Date"].duplicated().sum())

    # Kiem tra gia va volume
    numeric_columns = ["Open", "High", "Low", "Close", "Volume"]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print("\nGia tri thieu:")
    print(df[numeric_columns].isna().sum())

    print("\nGia tri khong hop le:")

    invalid_price = (
        (df["Open"] <= 0)
        | (df["High"] <= 0)
        | (df["Low"] <= 0)
        | (df["Close"] <= 0)
        | (df["High"] < df["Low"])
    )

    print("So dong:", invalid_price.sum())
    print("Volume am:", (df["Volume"] < 0).sum())

    print("\nKET THUC KIEM TRA:", symbol)


def main():
    for symbol in SYMBOLS:
        check_stock(symbol)

    print("\nDA KIEM TRA XONG 5 MA CO PHIEU.")


if __name__ == "__main__":
    main()
