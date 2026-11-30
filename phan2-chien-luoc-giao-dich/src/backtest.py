import sys
from pathlib import Path

import pandas as pd

# ==========================================
# 1. KHAI BAO DUONG DAN
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

DATA_DIR = BASE_DIR / "data" / "raw"
DATA_PATH = DATA_DIR / "AAPL.csv"          # giu lai de cac file cu con import duoc
RESULT_DIR = BASE_DIR / "results"

INITIAL_CAPITAL = 10000.0

# ==========================================
# 2. IMPORT CAC MODULE
# ==========================================

from src.indicators.ma import calculate_ma
from src.indicators.rsi import calculate_cutler_rsi

from src.strategies.ma_strategy import generate_ma_signals
from src.strategies.rsi_strategy import generate_rsi_signals
from src.analysis.performance import calculate_performance
from src.analysis.trade_analysis import analyze_trades
from src.analysis.cost_analysis import CostAnalyzer, TradingCostConfig


# ==========================================
# 3. CAU HINH CHI PHI GIAO DICH
# ==========================================

# Kich ban khong co chi phi
NO_COST_CONFIG = TradingCostConfig(
    commission_rate=0.0,
    slippage_rate=0.0
)

# Kich ban co chi phi
# Day la gia dinh kiem thu, khong phai muc phi
# thuc te duoc xac nhan cua Alpaca.
WITH_COST_CONFIG = TradingCostConfig(
    commission_rate=0.001,
    slippage_rate=0.001
)

NO_COST_ANALYZER = CostAnalyzer(NO_COST_CONFIG)

WITH_COST_ANALYZER = CostAnalyzer(WITH_COST_CONFIG)


# ==========================================
# 4. DOC DU LIEU (NHAN TEN MA)
# ==========================================

def load_data(symbol="AAPL"):

    print(f"DANG CHUAN BI DU LIEU {symbol}...")

    data_path = DATA_DIR / f"{symbol}.csv"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Khong tim thay file du lieu: {data_path}"
        )

    data = pd.read_csv(data_path)

    data.columns = [
        str(column).capitalize()
        for column in data.columns
    ]

    required_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Thieu cot du lieu: {column}"
            )

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    for column in [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(
        subset=required_columns
    )

    data = data.sort_values(
        "Date"
    ).reset_index(drop=True)

    print("TAI DU LIEU THANH CONG!")
    print("Tong so dong:", len(data))

    return data


# ==========================================
# 5. TINH CHI BAO VA TAO TIN HIEU
# ==========================================

def prepare_data(data):

    print("\nDANG TINH TOAN CHI BAO...")

    result = data.copy()

    result = calculate_ma(result)

    result["RSI_Cutler"] = calculate_cutler_rsi(
        result,
        period=14
    )

    result = generate_ma_signals(result)

    result = generate_rsi_signals(
        result,
        rsi_column="RSI_Cutler"
    )

    result = result.dropna(
        subset=[
            "MA20",
            "MA50",
            "RSI_Cutler"
        ]
    ).reset_index(drop=True)

    # MA ONLY
    result["MA_Only_Signal"] = result["MA_Signal"]

    # RSI ONLY
    result["RSI_Only_Signal"] = result["RSI_Signal"]

    # OR STRATEGY
    result["OR_Signal"] = "HOLD"

    for i in range(len(result)):

        ma_signal = result.loc[i, "MA_Signal"]
        rsi_signal = result.loc[i, "RSI_Signal"]

        if ma_signal == "BUY" and rsi_signal == "BUY":

            result.loc[i, "OR_Signal"] = "BUY"

        elif ma_signal == "SELL" and rsi_signal == "SELL":

            result.loc[i, "OR_Signal"] = "SELL"

        elif (
            ma_signal in ["BUY", "SELL"]
            and rsi_signal == "HOLD"
        ):

            result.loc[i, "OR_Signal"] = ma_signal

        elif (
            rsi_signal in ["BUY", "SELL"]
            and ma_signal == "HOLD"
        ):

            result.loc[i, "OR_Signal"] = rsi_signal

        else:

            result.loc[i, "OR_Signal"] = "HOLD"

    # AND EVENT STRATEGY
    result["AND_Signal"] = "HOLD"

    lookback_period = 5

    for i in range(len(result)):

        ma_signal = result.loc[i, "MA_Signal"]

        start_index = max(
            0,
            i - lookback_period
        )

        recent_rsi_signals = result.loc[
            start_index:i,
            "RSI_Signal"
        ].tolist()

        if (
            ma_signal == "BUY"
            and "BUY" in recent_rsi_signals
        ):

            result.loc[i, "AND_Signal"] = "BUY"

        elif (
            ma_signal == "SELL"
            and "SELL" in recent_rsi_signals
        ):

            result.loc[i, "AND_Signal"] = "SELL"

    # AND STATE STRATEGY
    result["AND_State_Signal"] = "HOLD"

    and_state_buy = (
        (result["MA20"] > result["MA50"])
        & (result["RSI_Cutler"] < 30)
    )

    and_state_sell = (
        (result["MA20"] < result["MA50"])
        & (result["RSI_Cutler"] > 70)
    )

    result.loc[
        and_state_buy,
        "AND_State_Signal"
    ] = "BUY"

    result.loc[
        and_state_sell,
        "AND_State_Signal"
    ] = "SELL"

    print("DA TINH XONG CHI BAO VA TIN HIEU!")

    return result


# ==========================================
# 6. CHIA DU LIEU TRAIN VA TEST
# ==========================================

def split_train_test(data):

    train = data[
        data["Date"].dt.year <= 2022
    ].copy()

    test = data[
        data["Date"].dt.year >= 2023
    ].copy()

    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    print("\n===== KIEM TRA DU LIEU BACKTEST =====")

    print("Tong so dong:", len(data))

    print("\nTRAIN:")
    print("So dong:", len(train))

    if not train.empty:
        print("Tu ngay:", train["Date"].min())
        print("Den ngay:", train["Date"].max())

    print("\nTEST:")
    print("So dong:", len(test))

    if not test.empty:
        print("Tu ngay:", test["Date"].min())
        print("Den ngay:", test["Date"].max())

    return train, test


# ==========================================
# 7. BACKTEST MOT CHIEN LUOC
#    Tin hieu phien i-1 -> khop lenh tai Open phien i
# ==========================================

def run_backtest(
    data,
    signal_column,
    initial_capital=INITIAL_CAPITAL,
    cost_analyzer=None
):

    data = data.copy().reset_index(drop=True)

    if data.empty:
        raise ValueError("Du lieu Backtest dang rong.")

    # Mac dinh khong co chi phi
    if cost_analyzer is None:
        cost_analyzer = NO_COST_ANALYZER

    commission_rate = (
        cost_analyzer.config.commission_rate
    )

    cash = float(initial_capital)
    shares = 0.0

    equity_values = []
    invested_values = []

    for i in range(len(data)):

        current_open = float(
            data.loc[i, "Open"]
        )

        current_close = float(
            data.loc[i, "Close"]
        )

        # Su dung tin hieu phien truoc
        if i > 0:

            previous_signal = data.loc[
                i - 1,
                signal_column
            ]

            # ==================================
            # BUY
            # ==================================

            if (
                previous_signal == "BUY"
                and shares == 0
                and cash > 0
            ):

                execution_price = (
                    cost_analyzer.calculate_execution_price(
                        current_open,
                        "BUY"
                    )
                )

                # Mua voi so tien bao gom commission
                shares = cash / (
                    execution_price
                    * (1 + commission_rate)
                )

                trade_value = (
                    shares * execution_price
                )

                commission = (
                    cost_analyzer.calculate_commission(
                        shares,
                        execution_price
                    )
                )

                cash -= (
                    trade_value + commission
                )

            # ==================================
            # SELL
            # ==================================

            elif (
                previous_signal == "SELL"
                and shares > 0
            ):

                execution_price = (
                    cost_analyzer.calculate_execution_price(
                        current_open,
                        "SELL"
                    )
                )

                trade_value = (
                    shares * execution_price
                )

                commission = (
                    cost_analyzer.calculate_commission(
                        shares,
                        execution_price
                    )
                )

                cash += (
                    trade_value - commission
                )

                shares = 0.0

        # ==================================
        # MARK TO MARKET
        # ==================================

        equity = (
            cash + shares * current_close
        )

        equity_values.append(equity)
        invested_values.append(shares * current_close)

    data["Equity"] = equity_values
    data["Invested"] = invested_values

    data["Daily_Return"] = (
        data["Equity"].pct_change()
    )

    return data


# ==========================================
# 8. BUY AND HOLD
# ==========================================

def run_buy_and_hold(
    data,
    initial_capital=INITIAL_CAPITAL,
    cost_analyzer=None
):

    data = data.copy().reset_index(drop=True)

    if data.empty:
        raise ValueError(
            "Khong co du lieu de chay Buy and Hold."
        )

    if cost_analyzer is None:
        cost_analyzer = NO_COST_ANALYZER

    first_close = float(
        data.loc[0, "Close"]
    )

    execution_price = (
        cost_analyzer.calculate_execution_price(
            first_close,
            "BUY"
        )
    )

    commission_rate = (
        cost_analyzer.config.commission_rate
    )

    shares = initial_capital / (
        execution_price
        * (1 + commission_rate)
    )

    data["Equity"] = (
        shares * data["Close"]
    )

    # Buy & Hold luon giu 100% von trong co phieu
    data["Invested"] = data["Equity"]

    data["Daily_Return"] = (
        data["Equity"].pct_change()
    )

    return data


# ==========================================
# 9. DANH GIA HIEU SUAT
# ==========================================

def evaluate_strategy(
    data,
    strategy_name,
    signal_column=None,
    buy_and_hold=False,
    cost_analyzer=None
):

    if buy_and_hold:

        backtest_data = run_buy_and_hold(
            data,
            INITIAL_CAPITAL,
            cost_analyzer
        )

    else:

        backtest_data = run_backtest(
            data,
            signal_column,
            INITIAL_CAPITAL,
            cost_analyzer
        )

    metrics = calculate_performance(
        backtest_data,
        INITIAL_CAPITAL
    )

    return {
        "Strategy": strategy_name,
        **metrics
    }


# ==========================================
# 10. PHAN TICH TRADE LOG
# ==========================================

def export_trade_analysis(
    test,
    scenario_name,
    cost_analyzer
):

    print("\n" + "=" * 70)
    print("TRADE ANALYSIS:", scenario_name)
    print("=" * 70)

    trade_strategies = {
        "MA-only": "MA_Only_Signal",
        "RSI-only": "RSI_Only_Signal",
        "MA+RSI_OR": "OR_Signal",
        "MA+RSI_AND_event": "AND_Signal",
        "MA+RSI_AND_state": "AND_State_Signal"
    }

    trade_summary = []

    for strategy_name, signal_column in trade_strategies.items():

        trade_log, trade_metrics = analyze_trades(
            test,
            signal_column,
            INITIAL_CAPITAL,
            cost_analyzer
        )

        print("\nCHIEN LUOC:", strategy_name)

        for metric, value in trade_metrics.items():
            print(f"{metric}: {value}")

        # Tao ten file theo kich ban
        if scenario_name == "No Costs":
            suffix = "no_costs"
        else:
            suffix = "with_costs"

        trade_path = (
            RESULT_DIR
            / f"trade_log_{strategy_name}_{suffix}.csv"
        )

        trade_log.to_csv(
            trade_path,
            index=False,
            encoding="utf-8-sig"
        )

        print("Da luu:", trade_path)

        trade_summary.append({
            "Scenario": scenario_name,
            "Strategy": strategy_name,
            **trade_metrics
        })

    trade_summary_df = pd.DataFrame(
        trade_summary
    )

    if scenario_name == "No Costs":
        suffix = "no_costs"
    else:
        suffix = "with_costs"

    summary_path = (
        RESULT_DIR
        / f"trade_analysis_summary_{suffix}.csv"
    )

    trade_summary_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDA LUU BANG TONG HOP:")
    print(summary_path)

    return trade_summary_df


# ==========================================
# 11. CHAY BACKTEST CHO MOT KICH BAN
# ==========================================

def run_scenario(
    train,
    test,
    strategies,
    scenario_name,
    cost_analyzer
):

    print("\n" + "=" * 70)
    print("KICH BAN:", scenario_name)
    print("=" * 70)

    print(
        "Commission:",
        cost_analyzer.config.commission_rate * 100,
        "%"
    )

    print(
        "Slippage:",
        cost_analyzer.config.slippage_rate * 100,
        "%"
    )

    # ======================================
    # BACKTEST TRAIN
    # ======================================

    print("\n" + "=" * 70)
    print("KET QUA BACKTEST TRAIN -", scenario_name)
    print("=" * 70)

    train_results = []

    for strategy_name, signal_column in strategies.items():

        result = evaluate_strategy(
            train,
            strategy_name,
            signal_column,
            cost_analyzer=cost_analyzer
        )

        train_results.append(result)

    train_results.append(
        evaluate_strategy(
            train,
            "Buy & Hold",
            buy_and_hold=True,
            cost_analyzer=cost_analyzer
        )
    )

    train_results_df = pd.DataFrame(
        train_results
    )

    print(
        train_results_df.to_string(index=False)
    )

    # ======================================
    # BACKTEST TEST
    # ======================================

    print("\n" + "=" * 70)
    print("KET QUA BACKTEST TEST -", scenario_name)
    print("=" * 70)

    test_results = []

    for strategy_name, signal_column in strategies.items():

        result = evaluate_strategy(
            test,
            strategy_name,
            signal_column,
            cost_analyzer=cost_analyzer
        )

        test_results.append(result)

    test_results.append(
        evaluate_strategy(
            test,
            "Buy & Hold",
            buy_and_hold=True,
            cost_analyzer=cost_analyzer
        )
    )

    test_results_df = pd.DataFrame(
        test_results
    )

    print(
        test_results_df.to_string(index=False)
    )

    # ======================================
    # LUU KET QUA
    # ======================================

    if scenario_name == "No Costs":

        suffix = "no_costs"

    else:

        suffix = "with_costs"

    train_path = (
        RESULT_DIR
        / f"backtest_train_{suffix}.csv"
    )

    test_path = (
        RESULT_DIR
        / f"backtest_test_{suffix}.csv"
    )

    train_results_df.to_csv(
        train_path,
        index=False,
        encoding="utf-8-sig"
    )

    test_results_df.to_csv(
        test_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDA LUU KET QUA BACKTEST:")
    print(train_path)
    print(test_path)

    # ======================================
    # TRADE ANALYSIS TEST
    # ======================================

    export_trade_analysis(
        test,
        scenario_name,
        cost_analyzer
    )

    return train_results_df, test_results_df


# ==========================================
# 12. CHUONG TRINH CHINH
#     Chay: python src/backtest.py [MA]   (mac dinh AAPL)
# ==========================================

def main(symbol="AAPL"):

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Doc du lieu
    data = load_data(symbol)

    # Tinh chi bao va tao tin hieu
    data = prepare_data(data)

    # Chia TRAIN va TEST
    train, test = split_train_test(data)

    # Danh sach chien luoc
    strategies = {
        "MA-only": "MA_Only_Signal",
        "RSI-only": "RSI_Only_Signal",
        "MA+RSI_OR": "OR_Signal",
        "MA+RSI_AND_event": "AND_Signal",
        "MA+RSI_AND_state": "AND_State_Signal"
    }

    # ======================================
    # THONG KE TIN HIEU
    # ======================================

    print("\n===== KIEM TRA SO LUONG TIN HIEU =====")

    for period_name, period_data in [
        ("TRAIN", train),
        ("TEST", test)
    ]:

        print(f"\n{period_name}:")

        for strategy_name, signal_column in strategies.items():

            print(f"\n{strategy_name}:")

            print(
                period_data[signal_column].value_counts()
            )

    # ======================================
    # KICH BAN 1: KHONG CHI PHI
    # ======================================

    no_cost_train, no_cost_test = run_scenario(
        train,
        test,
        strategies,
        "No Costs",
        NO_COST_ANALYZER
    )

    # ======================================
    # KICH BAN 2: CO CHI PHI
    # ======================================

    cost_train, cost_test = run_scenario(
        train,
        test,
        strategies,
        "With Costs",
        WITH_COST_ANALYZER
    )

    # ======================================
    # SO SANH KET QUA TEST
    # ======================================

    print("\n" + "=" * 80)
    print("SO SANH HIEU SUAT TEST: CO VA KHONG CO CHI PHI")
    print("=" * 80)

    comparison = no_cost_test[
        ["Strategy", "Total Return (%)", "CAGR (%)", "Sharpe Ratio"]
    ].merge(
        cost_test[
            ["Strategy", "Total Return (%)", "CAGR (%)", "Sharpe Ratio"]
        ],
        on="Strategy",
        suffixes=("_No_Costs", "_With_Costs")
    )

    comparison["Return Difference (%)"] = (
        comparison["Total Return (%)_With_Costs"]
        - comparison["Total Return (%)_No_Costs"]
    )

    comparison["Sharpe Difference"] = (
        comparison["Sharpe Ratio_With_Costs"]
        - comparison["Sharpe Ratio_No_Costs"]
    )

    print(
        comparison.to_string(index=False)
    )

    comparison_path = (
        RESULT_DIR / "cost_comparison_test.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDA LUU BANG SO SANH:")
    print(comparison_path)

    print("\nHOAN THANH BACKTEST VA PHAN TICH CHI PHI!")


# ==========================================
# 13. CHAY CHUONG TRINH
# ==========================================

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "AAPL")