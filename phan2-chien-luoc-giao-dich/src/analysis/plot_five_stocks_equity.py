
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. CAU HINH DUONG DAN
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]
RESULT_DIR = BASE_DIR / "results"

SYMBOLS = ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]

STRATEGIES = [
    "BUY_AND_HOLD",
    "MA_ONLY",
    "RSI_ONLY",
    "MA_RSI_OR",
    "MA_RSI_AND_STATE",
]


# ==========================================
# 2. TAO THU MUC LUU BIEU DO
# ==========================================

OUTPUT_DIR = RESULT_DIR / "five_stocks_equity_charts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. VE BIEU DO CHO TUNG CO PHIEU
# ==========================================

for symbol in SYMBOLS:

    file_path = (
        RESULT_DIR /
        f"five_strategy_test_equity_{symbol}.csv"
    )

    if not file_path.exists():
        print(f"KHONG TIM THAY FILE: {file_path}")
        continue

    df = pd.read_csv(file_path)

    # Chuyen cot Date thanh datetime
    df["Date"] = pd.to_datetime(df["Date"])

    # Sap xep theo thoi gian
    df = df.sort_values("Date")

    # Tao bieu do
    plt.figure(figsize=(14, 7))

    for strategy in STRATEGIES:

        if strategy not in df.columns:
            print(
                f"THIEU COT {strategy} TRONG FILE {symbol}"
            )
            continue

        plt.plot(
            df["Date"],
            df[strategy],
            label=strategy,
            linewidth=1.8
        )

    plt.title(
        f"Test Equity Curves - {symbol}",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Portfolio Value (USD)", fontsize=12)

    plt.legend(loc="best", fontsize=9)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    # Luu bieu do
    output_file = OUTPUT_DIR / f"equity_{symbol}.png"

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"DA LUU: {output_file}")


print("\nHOAN THANH VE BIEU DO 5 CO PHIEU!")
