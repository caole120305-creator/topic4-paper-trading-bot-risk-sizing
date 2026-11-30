
import sys
from pathlib import Path

import pandas as pd

# ==================================================
# 1. DUONG DAN VA CAU HINH
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]
RESULT_DIR = BASE_DIR / "results"

sys.path.insert(0, str(BASE_DIR))

SYMBOLS = ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]

RSI_PERIOD = 14
RSI_LOW = 30
RSI_HIGH = 70

INITIAL_CAPITAL = 10000.0

# Thong nhat voi five_strategy_train_test.py:
# Khong tinh phi giao dich va truot gia.
USE_COST = False

# ==================================================
# 2. IMPORT MODULE
# ==================================================

from src.backtest import (
    load_data,
    run_backtest,
    NO_COST_ANALYZER,
    WITH_COST_ANALYZER
)

from src.indicators.rsi import (
    calculate_cutler_rsi,
    calculate_wilder_rsi
)

from src.strategies.rsi_strategy import generate_rsi_signals

from src.analysis.performance import calculate_performance


COST_ANALYZER = (
    WITH_COST_ANALYZER if USE_COST
    else NO_COST_ANALYZER
)


# ==================================================
# 3. CHUAN BI DU LIEU RSI
# ==================================================

def prepare_rsi_data(data, symbol):

    print(f"\nDANG TINH RSI CHO {symbol}...")

    result = data.copy()

    result["Date"] = pd.to_datetime(result["Date"])

    result = result.sort_values("Date").reset_index(drop=True)

    # Tinh Cutler RSI
    result["RSI_Cutler"] = calculate_cutler_rsi(
        result,
        period=RSI_PERIOD
    )

    # Tinh Wilder RSI
    result["RSI_Wilder"] = calculate_wilder_rsi(
        result,
        period=RSI_PERIOD
    )

    # Chi giu cac phien co ca hai chi bao
    result = result.dropna(
        subset=["RSI_Cutler", "RSI_Wilder"]
    ).reset_index(drop=True)

    # Tao tin hieu Cutler
    cutler_data = generate_rsi_signals(
        result.copy(),
        rsi_column="RSI_Cutler"
    )

    result["Cutler_Signal"] = cutler_data["RSI_Signal"]

    # Tao tin hieu Wilder
    wilder_data = generate_rsi_signals(
        result.copy(),
        rsi_column="RSI_Wilder"
    )

    result["Wilder_Signal"] = wilder_data["RSI_Signal"]

    print(f"So phien hop le: {len(result)}")
    print(f"Tu ngay: {result['Date'].min()}")
    print(f"Den ngay: {result['Date'].max()}")

    return result


# ==================================================
# 4. CHIA TRAIN VA TEST
# ==================================================

def split_data(data):

    train = data[
        data["Date"].dt.year <= 2022
    ].copy()

    test = data[
        data["Date"].dt.year >= 2023
    ].copy()

    return {
        "Train": train.reset_index(drop=True),
        "Test": test.reset_index(drop=True),
        "Full": data.copy().reset_index(drop=True)
    }


# ==================================================
# 5. THONG KE TIN HIEU
# ==================================================

def calculate_signal_statistics(
    data,
    symbol,
    method,
    period_name
):

    rsi_column = f"RSI_{method}"
    signal_column = f"{method}_Signal"

    sessions = len(data)

    below_30 = int(
        (data[rsi_column] < RSI_LOW).sum()
    )

    above_70 = int(
        (data[rsi_column] > RSI_HIGH).sum()
    )

    buy = int(
        (data[signal_column] == "BUY").sum()
    )

    sell = int(
        (data[signal_column] == "SELL").sum()
    )

    hold = int(
        (data[signal_column] == "HOLD").sum()
    )

    return {
        "Symbol": symbol,
        "Period": period_name,
        "Method": method,
        "Sessions": sessions,

        "RSI_Below_30": below_30,
        "RSI_Above_70": above_70,

        "BUY": buy,
        "SELL": sell,
        "HOLD": hold,

        "Below_30_Rate_Pct": (
            below_30 / sessions * 100 if sessions else 0
        ),

        "Above_70_Rate_Pct": (
            above_70 / sessions * 100 if sessions else 0
        ),

        "BUY_Rate_Pct": (
            buy / sessions * 100 if sessions else 0
        ),

        "SELL_Rate_Pct": (
            sell / sessions * 100 if sessions else 0
        )
    }


# ==================================================
# 6. BACKTEST
# ==================================================

def evaluate_rsi_strategy(
    data,
    symbol,
    method,
    period_name
):

    if data.empty:
        raise ValueError(
            f"Du lieu {symbol} - {period_name} dang rong."
        )

    signal_column = f"{method}_Signal"

    backtest_data = run_backtest(
        data=data.copy(),
        signal_column=signal_column,
        initial_capital=INITIAL_CAPITAL,
        cost_analyzer=COST_ANALYZER
    )

    metrics = calculate_performance(
        backtest_data,
        INITIAL_CAPITAL
    )

    result = {
        "Symbol": symbol,
        "Period": period_name,
        "Method": method,
        "Sessions": len(data),
        **metrics
    }

    # Luu equity curve rieng tung ma
    equity_data = backtest_data[
        ["Date", "Equity", "Daily_Return", "Invested"]
    ].copy()

    equity_filename = (
        f"rsi_{symbol}_{method.lower()}_"
        f"{period_name.lower()}_equity_v2.csv"
    )

    equity_data.to_csv(
        RESULT_DIR / equity_filename,
        index=False
    )

    return result


# ==================================================
# 7. SO SANH KHAC BIET GIUA HAI PHUONG PHAP
# ==================================================

def calculate_daily_difference(data, symbol):

    difference = pd.DataFrame({
        "Symbol": symbol,
        "Date": data["Date"],

        "Cutler_RSI": data["RSI_Cutler"],
        "Wilder_RSI": data["RSI_Wilder"],

        "Cutler_Signal": data["Cutler_Signal"],
        "Wilder_Signal": data["Wilder_Signal"]
    })

    difference["Period"] = difference["Date"].dt.year.map(
        lambda year: "Train" if year <= 2022 else "Test"
    )

    difference["RSI_Difference"] = (
        difference["Cutler_RSI"]
        - difference["Wilder_RSI"]
    ).abs()

    difference["Signal_Disagreement"] = (
        difference["Cutler_Signal"]
        != difference["Wilder_Signal"]
    )

    return difference


def summarize_disagreement(difference):

    results = []

    for period_name in ["Train", "Test", "Full"]:

        if period_name == "Full":
            subset = difference
        else:
            subset = difference[
                difference["Period"] == period_name
            ]

        sessions = len(subset)

        disagreements = int(
            subset["Signal_Disagreement"].sum()
        )

        results.append({
            "Period": period_name,
            "Sessions": sessions,
            "Disagreement_Count": disagreements,

            "Disagreement_Rate_Pct": (
                disagreements / sessions * 100
                if sessions else 0
            ),

            "Mean_Absolute_RSI_Difference": (
                subset["RSI_Difference"].mean()
                if sessions else 0
            )
        })

    return pd.DataFrame(results)


# ==================================================
# 8. TONG HOP THONG KE TIN HIEU
# ==================================================

def aggregate_signal_statistics(signal_df):

    results = []

    group_columns = ["Period", "Method"]

    for (period, method), group in signal_df.groupby(
        group_columns
    ):

        sessions = int(group["Sessions"].sum())

        below = int(group["RSI_Below_30"].sum())
        above = int(group["RSI_Above_70"].sum())

        buy = int(group["BUY"].sum())
        sell = int(group["SELL"].sum())
        hold = int(group["HOLD"].sum())

        results.append({
            "Scope": "ALL_5_SYMBOLS",
            "Period": period,
            "Method": method,
            "Sessions": sessions,

            "RSI_Below_30": below,
            "RSI_Above_70": above,

            "BUY": buy,
            "SELL": sell,
            "HOLD": hold,

            "Below_30_Rate_Pct": (
                below / sessions * 100 if sessions else 0
            ),

            "Above_70_Rate_Pct": (
                above / sessions * 100 if sessions else 0
            ),

            "BUY_Rate_Pct": (
                buy / sessions * 100 if sessions else 0
            ),

            "SELL_Rate_Pct": (
                sell / sessions * 100 if sessions else 0
            )
        })

    return pd.DataFrame(results)


# ==================================================
# 9. TONG HOP HIỆU SUAT BACKTEST
# ==================================================

def aggregate_performance(performance_df):

    metric_columns = [
        "Total Return (%)",
        "CAGR (%)",
        "Volatility (%)",
        "Sharpe Ratio",
        "Maximum Drawdown (%)",
        "Return / MaxDD",
        "Avg Capital Utilization (%)"
    ]

    results = []

    for (period, method), group in performance_df.groupby(
        ["Period", "Method"]
    ):

        row = {
            "Scope": "ALL_5_SYMBOLS",
            "Period": period,
            "Method": method,
            "Symbol_Count": group["Symbol"].nunique()
        }

        for column in metric_columns:

            row[f"{column} Mean"] = group[column].mean()
            row[f"{column} Median"] = group[column].median()

        results.append(row)

    return pd.DataFrame(results)


# ==================================================
# 10. CHUONG TRINH CHINH
# ==================================================

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)
    print("CUTLER RSI VS WILDER RSI - VERSION 2")
    print("PHAN TICH 5 MA CO PHIEU")
    print("=" * 75)

    print(f"RSI period: {RSI_PERIOD}")
    print(f"RSI thresholds: BUY < {RSI_LOW}, SELL > {RSI_HIGH}")
    print(f"Initial capital: {INITIAL_CAPITAL}")
    print(f"Use transaction costs: {USE_COST}")

    signal_results = []
    performance_results = []
    daily_difference_results = []

    successful_symbols = []
    failed_symbols = []

    # ----------------------------------------------
    # PHAN TICH TUNG MA
    # ----------------------------------------------

    for symbol in SYMBOLS:

        print("\n" + "=" * 65)
        print(f"DANG PHAN TICH: {symbol}")
        print("=" * 65)

        try:

            raw_data = load_data(symbol)

            data = prepare_rsi_data(
                raw_data,
                symbol
            )

            datasets = split_data(data)

            if datasets["Train"].empty or datasets["Test"].empty:
                raise ValueError(
                    f"{symbol}: Train hoac Test khong co du lieu."
                )

            # --------------------------------------
            # THONG KE TIN HIEU
            # --------------------------------------

            for period_name, period_data in datasets.items():

                for method in ["Cutler", "Wilder"]:

                    signal_results.append(
                        calculate_signal_statistics(
                            period_data,
                            symbol,
                            method,
                            period_name
                        )
                    )

            # --------------------------------------
            # BACKTEST TRAIN VA TEST
            # --------------------------------------

            for period_name in ["Train", "Test"]:

                period_data = datasets[period_name]

                for method in ["Cutler", "Wilder"]:

                    result = evaluate_rsi_strategy(
                        period_data,
                        symbol,
                        method,
                        period_name
                    )

                    performance_results.append(result)

            # --------------------------------------
            # SO SANH RSI HANG NGAY
            # --------------------------------------

            daily_difference = calculate_daily_difference(
                data,
                symbol
            )

            daily_difference_results.append(
                daily_difference
            )

            successful_symbols.append(symbol)

            print(f"\nHOAN THANH {symbol}!")

        except Exception as error:

            failed_symbols.append({
                "Symbol": symbol,
                "Error": str(error)
            })

            print(f"\nLOI KHI PHAN TICH {symbol}: {error}")

    # ----------------------------------------------
    # KIEM TRA KET QUA
    # ----------------------------------------------

    if not successful_symbols:
        raise RuntimeError(
            "Khong co ma nao phan tich thanh cong."
        )

    signal_df = pd.DataFrame(signal_results)

    performance_df = pd.DataFrame(performance_results)

    difference_df = pd.concat(
        daily_difference_results,
        ignore_index=True
    )

    # ----------------------------------------------
    # 1. TIN HIEU THEO TUNG MA
    # ----------------------------------------------

    signal_df.to_csv(
        RESULT_DIR / "rsi_method_signal_v2_by_symbol.csv",
        index=False
    )

    signal_summary = aggregate_signal_statistics(
        signal_df
    )

    signal_summary.to_csv(
        RESULT_DIR / "rsi_method_signal_v2_summary.csv",
        index=False
    )

    # ----------------------------------------------
    # 2. HIEU SUAT THEO TUNG MA
    # ----------------------------------------------

    performance_df.to_csv(
        RESULT_DIR / "rsi_method_performance_v2_by_symbol.csv",
        index=False
    )

    performance_summary = aggregate_performance(
        performance_df
    )

    performance_summary.to_csv(
        RESULT_DIR / "rsi_method_performance_v2_summary.csv",
        index=False
    )

    # ----------------------------------------------
    # 3. KHAC BIET TIN HIEU
    # ----------------------------------------------

    difference_df.to_csv(
        RESULT_DIR / "rsi_method_daily_v2_by_symbol.csv",
        index=False
    )

    disagreement_by_symbol = []

    for symbol, group in difference_df.groupby("Symbol"):

        summary = summarize_disagreement(group)

        summary.insert(0, "Symbol", symbol)

        disagreement_by_symbol.append(summary)

    disagreement_by_symbol_df = pd.concat(
        disagreement_by_symbol,
        ignore_index=True
    )

    disagreement_by_symbol_df.to_csv(
        RESULT_DIR / "rsi_method_disagreement_v2_by_symbol.csv",
        index=False
    )

    disagreement_summary = summarize_disagreement(
        difference_df
    )

    disagreement_summary.insert(
        0,
        "Scope",
        "ALL_5_SYMBOLS"
    )

    disagreement_summary.to_csv(
        RESULT_DIR / "rsi_method_disagreement_v2_summary.csv",
        index=False
    )

    # ----------------------------------------------
    # 4. DANH SACH MA LOI
    # ----------------------------------------------

    if failed_symbols:

        pd.DataFrame(failed_symbols).to_csv(
            RESULT_DIR / "rsi_method_failed_symbols_v2.csv",
            index=False
        )

    # ----------------------------------------------
    # 5. IN KET QUA
    # ----------------------------------------------

    print("\n" + "=" * 75)
    print("TONG HOP TIN HIEU RSI - 5 MA")
    print("=" * 75)

    print(signal_summary.round(3).to_string(index=False))

    print("\n" + "=" * 75)
    print("TONG HOP HIEU SUAT BACKTEST - 5 MA")
    print("=" * 75)

    print(performance_summary.round(3).to_string(index=False))

    print("\n" + "=" * 75)
    print("TY LE KHAC BIET TIN HIEU CUTLER - WILDER")
    print("=" * 75)

    print(disagreement_summary.round(4).to_string(index=False))

    print("\n" + "=" * 75)
    print("KET QUA CHAY")
    print("=" * 75)

    print("Thanh cong:", successful_symbols)
    print("That bai:", failed_symbols)

    print("\nSo dong thong ke tin hieu:", len(signal_df))
    print("So dong backtest:", len(performance_df))
    print("So dong so sanh RSI:", len(difference_df))

    print("\nDA XUAT CAC FILE KET QUA V2:")
    print(RESULT_DIR)

    print("\nHOAN THANH!")


if __name__ == "__main__":
    main()
