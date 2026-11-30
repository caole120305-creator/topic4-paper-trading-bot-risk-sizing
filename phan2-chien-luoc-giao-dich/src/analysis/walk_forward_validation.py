
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# 1. KHAI BAO DUONG DAN
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. IMPORT DU LIEU
# =========================================================

from src.backtest import (
    load_data,
    prepare_data,
    INITIAL_CAPITAL
)


# =========================================================
# 3. CAU HINH WALK-FORWARD
# =========================================================

TRAIN_YEARS = 2
TEST_MONTHS = 6

# Chi phi giao dich
COMMISSION_RATE = 0.001
SLIPPAGE_RATE = 0.001

# Von ban dau cho moi cua so TEST
STARTING_CAPITAL = INITIAL_CAPITAL


# =========================================================
# 4. CAC CHIEN LUOC CAN KIEM DINH
# =========================================================

STRATEGIES = {
    "MA-only": "MA_Only_Signal",
    "RSI-only": "RSI_Only_Signal",
    "MA+RSI_OR": "OR_Signal",
    "MA+RSI_AND_state": "AND_State_Signal"
}


# =========================================================
# 5. CHUAN HOA DU LIEU NGAY THANG
# =========================================================

def normalize_date_index(data):

    data = data.copy()

    # Neu index da la DatetimeIndex
    if isinstance(data.index, pd.DatetimeIndex):

        data.index = pd.to_datetime(data.index)

    else:

        date_columns = [
            "Date",
            "date",
            "timestamp",
            "Timestamp",
            "datetime",
            "Datetime"
        ]

        date_column = None

        for column in date_columns:

            if column in data.columns:
                date_column = column
                break

        if date_column is None:

            raise ValueError(
                "Khong tim thay cot ngay thang trong du lieu!"
            )

        data[date_column] = pd.to_datetime(
            data[date_column],
            errors="coerce"
        )

        data = data.set_index(date_column)

    # Loai bo ngay khong hop le
    data = data[~data.index.isna()]

    # Sap xep theo thoi gian
    data = data.sort_index()

    # Dam bao index khong trung lap
    data = data[~data.index.duplicated(keep="first")]

    # Tao lai cot Date de tuong thich voi cac ham khac
    data["Date"] = data.index

    return data


# =========================================================
# 6. KIEM TRA DU LIEU
# =========================================================

def validate_data(data):

    required_columns = [
        "Open",
        "Close"
    ]

    for column in required_columns:

        if column not in data.columns:

            raise ValueError(
                f"Thieu cot bat buoc: {column}"
            )

    for strategy_name, signal_column in STRATEGIES.items():

        if signal_column not in data.columns:

            raise ValueError(
                f"Chien luoc {strategy_name} thieu cot "
                f"{signal_column}"
            )

    if data.empty:

        raise ValueError("Du lieu rong!")

    if data["Open"].isna().any():

        raise ValueError("Cot Open co gia tri rong!")

    if data["Close"].isna().any():

        raise ValueError("Cot Close co gia tri rong!")

    print("\n===== KIEM TRA DU LIEU =====")

    print("Tong so dong:", len(data))

    print("Ngay bat dau:", data.index.min())

    print("Ngay ket thuc:", data.index.max())

    print("\nCac cot tin hieu:")

    for name, column in STRATEGIES.items():

        print(f"{name}: {column} -> OK")


# =========================================================
# 7. TINH CHI PHI GIAO DICH
# =========================================================

def calculate_buy_price(market_price):

    return market_price * (1 + SLIPPAGE_RATE)


def calculate_sell_price(market_price):

    return market_price * (1 - SLIPPAGE_RATE)


def calculate_commission(quantity, execution_price):

    return (
        quantity
        * execution_price
        * COMMISSION_RATE
    )


# =========================================================
# 8. BACKTEST MOT CUA SO TEST
# =========================================================

def run_walk_forward_backtest(
    full_data,
    test_start,
    test_end,
    signal_column
):

    cash = float(STARTING_CAPITAL)

    shares = 0.0

    equity_values = []

    daily_returns = []

    trade_count = 0

    # Tim vi tri ngay dau tien cua TEST
    start_position = full_data.index.searchsorted(
        test_start
    )

    end_position = full_data.index.searchsorted(
        test_end,
        side="right"
    )

    if start_position >= len(full_data):

        raise ValueError("Khong tim thay du lieu TEST!")

    # Can co ngay truoc TEST de lay tin hieu
    # cua ngay truoc va giao dich tai Open ngay TEST
    calculation_start = max(0, start_position - 1)

    test_dates = full_data.index[
        start_position:end_position
    ]

    previous_equity = cash

    for i in range(
        calculation_start,
        end_position
    ):

        current_date = full_data.index[i]

        current_row = full_data.iloc[i]

        # Lay tin hieu cua NGAY TRUOC
        if i > 0:

            previous_row = full_data.iloc[i - 1]

            signal = previous_row[signal_column]

        else:

            signal = "HOLD"

        open_price = float(current_row["Open"])

        close_price = float(current_row["Close"])

        # Chi giao dich trong khoang TEST
        is_test_day = current_date >= test_start

        if is_test_day:

            # =============================================
            # LENH BUY
            # =============================================

            if signal == "BUY" and shares == 0:

                execution_price = calculate_buy_price(
                    open_price
                )

                # Tinh so co phieu co the mua
                # Bao gom ca commission
                quantity = cash / (
                    execution_price
                    * (1 + COMMISSION_RATE)
                )

                if quantity > 0:

                    commission = calculate_commission(
                        quantity,
                        execution_price
                    )

                    total_cost = (
                        quantity * execution_price
                        + commission
                    )

                    cash -= total_cost

                    shares += quantity

                    trade_count += 1

            # =============================================
            # LENH SELL
            # =============================================

            elif signal == "SELL" and shares > 0:

                execution_price = calculate_sell_price(
                    open_price
                )

                commission = calculate_commission(
                    shares,
                    execution_price
                )

                proceeds = (
                    shares * execution_price
                    - commission
                )

                cash += proceeds

                shares = 0.0

                trade_count += 1

            # =============================================
            # TINH EQUITY CUOI NGAY
            # =============================================

            equity = cash + shares * close_price

            equity_values.append(equity)

            daily_return = (
                equity / previous_equity - 1
                if previous_equity > 0
                else 0
            )

            daily_returns.append(daily_return)

            previous_equity = equity

    # Tao DataFrame ket qua
    result = full_data.loc[test_dates].copy()

    result["Equity"] = equity_values

    result["Daily_Return"] = daily_returns

    result["Date"] = result.index

    result["Daily_Return"] = (
        result["Daily_Return"].replace(
            [np.inf, -np.inf],
            np.nan
        ).fillna(0)
    )

    result.attrs["trade_count"] = trade_count

    return result


# =========================================================
# 9. TINH CAC CHI SO HIEU SUAT
# =========================================================

def calculate_metrics(data):

    if data.empty:

        return {}

    equity = data["Equity"].astype(float)

    daily_returns = (
        data["Daily_Return"]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    initial_equity = float(STARTING_CAPITAL)

    final_equity = float(equity.iloc[-1])

    total_return = (
        final_equity / initial_equity - 1
    ) * 100

    # So nam kiem dinh
    days = (
        data.index[-1] - data.index[0]
    ).days

    years = max(days / 365.25, 1 / 365.25)

    # CAGR
    if final_equity > 0:

        cagr = (
            (final_equity / initial_equity)
            ** (1 / years)
            - 1
        ) * 100

    else:

        cagr = -100.0

    # Sharpe Ratio
    if (
        len(daily_returns) > 1
        and daily_returns.std() > 0
    ):

        sharpe_ratio = (
            daily_returns.mean()
            / daily_returns.std()
            * np.sqrt(252)
        )

    else:

        sharpe_ratio = 0.0

    # Maximum Drawdown
    running_max = equity.cummax()

    drawdown = (
        equity / running_max - 1
    ) * 100

    max_drawdown = float(drawdown.min())

    # Volatility
    volatility = (
        daily_returns.std() * np.sqrt(252) * 100
    )

    # So ngay giao dich
    trading_days = len(data)

    # So lan mua / ban
    trade_count = data.attrs.get(
        "trade_count",
        0
    )

    return {
        "Start Date": data.index[0].strftime("%Y-%m-%d"),

        "End Date": data.index[-1].strftime("%Y-%m-%d"),

        "Trading Days": trading_days,

        "Trade Count": trade_count,

        "Initial Capital": initial_equity,

        "Final Equity": final_equity,

        "Total Return (%)": total_return,

        "CAGR (%)": cagr,

        "Sharpe Ratio": sharpe_ratio,

        "Maximum Drawdown (%)": max_drawdown,

        "Volatility (%)": volatility
    }


# =========================================================
# 10. TAO CAC CUA SO WALK-FORWARD
# =========================================================

def generate_windows(date_index):

    windows = []

    first_date = date_index.min()

    last_date = date_index.max()

    test_start = first_date + pd.DateOffset(
        years=TRAIN_YEARS
    )

    window_number = 1

    while test_start <= last_date:

        train_start = (
            test_start
            - pd.DateOffset(years=TRAIN_YEARS)
        )

        test_end = (
            test_start
            + pd.DateOffset(months=TEST_MONTHS)
        )

        train_data_start = max(
            train_start,
            first_date
        )

        train_data = date_index[
            (date_index >= train_data_start)
            & (date_index < test_start)
        ]

        test_data = date_index[
            (date_index >= test_start)
            & (date_index < test_end)
        ]

        if len(train_data) > 0 and len(test_data) > 0:

            windows.append({

                "window": window_number,

                "train_start": train_data.min(),

                "train_end": train_data.max(),

                "test_start": test_data.min(),

                "test_end": test_data.max()

            })

            window_number += 1

        test_start = (
            test_start
            + pd.DateOffset(months=TEST_MONTHS)
        )

    return windows


# =========================================================
# 11. CHAY WALK-FORWARD VALIDATION
# =========================================================

def run_walk_forward(data):

    windows = generate_windows(data.index)

    print("\nSO CUA SO KIEM DINH:", len(windows))

    all_results = []

    for window in windows:

        window_number = window["window"]

        train_start = window["train_start"]

        train_end = window["train_end"]

        test_start = window["test_start"]

        test_end = window["test_end"]

        print("\n" + "=" * 70)

        print("WINDOW:", window_number)

        print(
            "TRAIN:",
            train_start.date(),
            "->",
            train_end.date()
        )

        print(
            "TEST:",
            test_start.date(),
            "->",
            test_end.date()
        )

        train_data = data.loc[
            (data.index >= train_start)
            & (data.index < test_start)
        ]

        test_data = data.loc[
            (data.index >= test_start)
            & (data.index <= test_end)
        ]

        print("SO DONG TRAIN:", len(train_data))

        print("SO DONG TEST:", len(test_data))

        if test_data.empty:

            print("BO QUA WINDOW DO KHONG CO DU LIEU TEST")

            continue

        for strategy_name, signal_column in STRATEGIES.items():

            print(
                "\nDang kiem dinh:",
                strategy_name
            )

            test_result = run_walk_forward_backtest(
                full_data=data,
                test_start=test_start,
                test_end=test_end,
                signal_column=signal_column
            )

            metrics = calculate_metrics(
                test_result
            )

            metrics["Window"] = window_number

            metrics["Strategy"] = strategy_name

            metrics["Train Start"] = (
                train_start.strftime("%Y-%m-%d")
            )

            metrics["Train End"] = (
                train_end.strftime("%Y-%m-%d")
            )

            metrics["Test Start"] = (
                test_start.strftime("%Y-%m-%d")
            )

            metrics["Test End"] = (
                test_end.strftime("%Y-%m-%d")
            )

            all_results.append(metrics)

            print(
                "Total Return:",
                round(metrics["Total Return (%)"], 2),
                "%"
            )

            print(
                "Sharpe Ratio:",
                round(metrics["Sharpe Ratio"], 4)
            )

            print(
                "Maximum Drawdown:",
                round(metrics["Maximum Drawdown (%)"], 2),
                "%"
            )

            print(
                "Trade Count:",
                metrics["Trade Count"]
            )

    return pd.DataFrame(all_results)


# =========================================================
# 12. TONG HOP KET QUA
# =========================================================

def summarize_results(results):

    if results.empty:

        print("KHONG CO KET QUA DE TONG HOP!")

        return pd.DataFrame()

    summary = (
        results
        .groupby("Strategy")
        .agg({

            "Total Return (%)": ["mean", "std", "min", "max"],

            "CAGR (%)": ["mean", "std"],

            "Sharpe Ratio": ["mean", "std"],

            "Maximum Drawdown (%)": ["mean", "min"],

            "Volatility (%)": ["mean"],

            "Trade Count": ["sum", "mean"]

        })
    )

    summary.columns = [
        "_".join(column).strip()
        for column in summary.columns
    ]

    summary = summary.reset_index()

    return summary


# =========================================================
# 13. HAM MAIN
# =========================================================

def main():

    print("DANG TAI DU LIEU...")

    raw_data = load_data()

    print("\nDANG CHUAN BI DU LIEU...")

    data = prepare_data(raw_data)

    data = normalize_date_index(data)

    validate_data(data)

    # Kiem tra du lieu
    print("\n===== KIEM TRA NGAY THANG =====")

    print("KIEU INDEX:", type(data.index))

    print("NGAY BAT DAU:", data.index.min())

    print("NGAY KET THUC:", data.index.max())

    print("TONG SO DONG:", len(data))

    # Chay Walk-Forward
    results = run_walk_forward(data)

    if results.empty:

        print("\nKHONG CO KET QUA WALK-FORWARD!")

        return

    # Tong hop
    summary = summarize_results(results)

    # Luu ket qua
    results_path = (
        RESULT_DIR / "walk_forward_results.csv"
    )

    summary_path = (
        RESULT_DIR / "walk_forward_summary.csv"
    )

    results.to_csv(
        results_path,
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Hien thi
    print("\n" + "=" * 70)

    print("KET QUA WALK-FORWARD VALIDATION")

    print("=" * 70)

    print(results.to_string(index=False))

    print("\n===== TONG HOP THEO CHIEN LUOC =====")

    print(summary.to_string(index=False))

    print("\nDA LUU KET QUA:")

    print(results_path)

    print(summary_path)

    print("\nHOAN THANH WALK-FORWARD VALIDATION!")


# =========================================================
# 14. CHAY CHUONG TRINH
# =========================================================

if __name__ == "__main__":

    main()
