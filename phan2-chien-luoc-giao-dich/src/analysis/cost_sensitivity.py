
import sys
from pathlib import Path

import pandas as pd

# ============================================================
# 1. DUONG DAN VA IMPORT
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
RESULT_DIR = BASE_DIR / "results"

sys.path.insert(0, str(BASE_DIR))

from src.backtest import (
    load_data,
    run_backtest,
    run_buy_and_hold,
    INITIAL_CAPITAL
)

from src.analysis.cost_analysis import (
    CostAnalyzer,
    TradingCostConfig
)

from src.analysis.performance import calculate_performance

from src.analysis.five_strategy_train_test import (
    add_indicators,
    build_signal,
    split_train_test
)


# ============================================================
# 2. CAU HINH NGHIEN CUU
# ============================================================

SYMBOLS = [
    "AAPL",
    "TSLA",
    "NVDA",
    "GOOGL",
    "MSFT"
]

STRATEGIES = [
    "MA_ONLY",
    "RSI_ONLY",
    "MA_RSI_OR",
    "MA_RSI_AND_STATE",
    "OR_PAPER",
    "BUY_AND_HOLD"
]

PARAMETER_PATH = (
    RESULT_DIR / "five_strategy_selected_parameters.csv"
)

# Commission va Slippage la ty le gia dinh moi chieu giao dich.
# Khong phai muc phi thuc te duoc xac nhan cua broker.

COST_SCENARIOS = [
    {
        "Scenario": "No Costs",
        "Commission": 0.0,
        "Slippage": 0.0
    },
    {
        "Scenario": "Low Costs",
        "Commission": 0.0005,
        "Slippage": 0.0005
    },
    {
        "Scenario": "Base Costs",
        "Commission": 0.001,
        "Slippage": 0.001
    },
    {
        "Scenario": "High Costs",
        "Commission": 0.002,
        "Slippage": 0.002
    },
    {
        "Scenario": "Very High Costs",
        "Commission": 0.005,
        "Slippage": 0.005
    }
]


# ============================================================
# 3. DOC THAM SO TOI UU TREN TRAIN
# ============================================================

def load_selected_parameters():

    if not PARAMETER_PATH.exists():
        raise FileNotFoundError(
            f"Khong tim thay file tham so: {PARAMETER_PATH}"
        )

    params_df = pd.read_csv(PARAMETER_PATH)

    required_columns = [
        "Symbol",
        "Strategy",
        "short",
        "long",
        "rsi_period",
        "buy_level",
        "sell_level"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in params_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"File tham so thieu cot: {missing_columns}"
        )

    return params_df


def get_symbol_parameters(params_df, symbol):

    symbol_df = params_df[
        params_df["Symbol"] == symbol
    ].copy()

    parameter_dict = {}

    for strategy in STRATEGIES:

        if strategy == "BUY_AND_HOLD":
            continue

        row = symbol_df[
            symbol_df["Strategy"] == strategy
        ]

        if len(row) != 1:
            raise ValueError(
                f"Khong tim thay duy nhat tham so "
                f"{strategy} cho {symbol}."
            )

        row = row.iloc[0]

        config = {}

        for key in [
            "short",
            "long",
            "rsi_period",
            "buy_level",
            "sell_level"
        ]:

            value = row[key]

            if pd.notna(value):

                if key in ["short", "long", "rsi_period"]:
                    value = int(value)
                else:
                    value = float(value)

                config[key] = value

        parameter_dict[strategy] = config

    return parameter_dict


# ============================================================
# 4. CHUAN BI DU LIEU TEST
# ============================================================

def prepare_test_data(symbol):

    data = load_data(symbol)

    if data.empty:
        raise ValueError(
            f"Du lieu {symbol} dang rong."
        )

    data = data.copy()

    if "Date" not in data.columns:
        raise ValueError(
            f"Du lieu {symbol} khong co cot Date."
        )

    data["Date"] = pd.to_datetime(data["Date"])

    data = (
        data.sort_values("Date")
        .reset_index(drop=True)
    )

    # Tinh chi bao tren toan bo chuoi du lieu.
    # Cac chi bao rolling chi su dung du lieu qua khu.
    data = add_indicators(data)

    train, test = split_train_test(data)

    if test.empty:
        raise ValueError(
            f"Khong co du lieu Test cho {symbol}."
        )

    return data, train, test


# ============================================================
# 5. TAO TIN HIEU CHO CAC CHIEN LUOC
# ============================================================

def build_test_signals(data, test, selected_parameters):

    signals = {}

    for strategy in STRATEGIES:

        if strategy == "BUY_AND_HOLD":
            continue

        config = selected_parameters[strategy]

        # OR_PAPER su dung logic MA_RSI_OR
        # voi bo tham so co dinh da duoc luu trong file parameters.
        signal_strategy = strategy

        if strategy == "OR_PAPER":
            signal_strategy = "MA_RSI_OR"

        full_signal = build_signal(
            data,
            signal_strategy,
            config
        )

        test_signal = (
            full_signal.loc[test.index]
            .reset_index(drop=True)
        )

        signals[strategy] = test_signal

    return signals


# ============================================================
# 6. THONG KE SO LENH VA CHI PHI GIAO DICH
# ============================================================

def calculate_trade_statistics(
    data,
    signal,
    analyzer,
    initial_capital=INITIAL_CAPITAL,
    buy_and_hold=False
):
    """
    Thong ke so lenh va chi phi giao dich.

    Quy tac:
    - Tin hieu ngay truoc duoc thuc hien tai Open ngay tiep theo.
    - BUY khi chua nam giu co phieu.
    - SELL khi dang nam giu co phieu.
    - Khong ep dong vi the o ngay cuoi.
    - Slippage duoc tinh thong qua chenh lech gia khop lenh.
    - Commission duoc tinh tren gia tri giao dich.
    """

    commission_rate = analyzer.config.commission_rate

    cash = float(initial_capital)
    shares = 0.0

    buy_count = 0
    sell_count = 0

    total_commission = 0.0
    total_slippage = 0.0

    data = data.copy().reset_index(drop=True)

    # --------------------------------------------------------
    # 6.1. BUY AND HOLD
    # --------------------------------------------------------

    if buy_and_hold:

        market_price = float(data.iloc[0]["Close"])

        execution_price = analyzer.calculate_execution_price(
            market_price,
            "BUY"
        )

        shares = initial_capital / (
            execution_price * (1 + commission_rate)
        )

        commission = analyzer.calculate_commission(
            shares,
            execution_price
        )

        slippage = abs(
            execution_price - market_price
        ) * shares

        buy_count = 1

        total_commission += commission
        total_slippage += slippage

    # --------------------------------------------------------
    # 6.2. CAC CHIEN LUOC CHU DONG
    # --------------------------------------------------------

    else:

        if signal is None:
            raise ValueError(
                "Can co signal cho chien luoc chu dong."
            )

        signal = signal.reset_index(drop=True)

        if len(signal) != len(data):
            raise ValueError(
                "So dong signal khong khop voi so dong data."
            )

        for i in range(1, len(data)):

            current_open = float(data.loc[i, "Open"])

            previous_signal = signal.iloc[i - 1]

            # ------------------------------------------------
            # BUY
            # ------------------------------------------------

            if (
                previous_signal == "BUY"
                and shares == 0
                and cash > 0
            ):

                execution_price = analyzer.calculate_execution_price(
                    current_open,
                    "BUY"
                )

                shares = cash / (
                    execution_price * (1 + commission_rate)
                )

                commission = analyzer.calculate_commission(
                    shares,
                    execution_price
                )

                slippage = abs(
                    execution_price - current_open
                ) * shares

                trade_value = shares * execution_price

                cash -= trade_value + commission

                total_commission += commission
                total_slippage += slippage

                buy_count += 1

            # ------------------------------------------------
            # SELL
            # ------------------------------------------------

            elif (
                previous_signal == "SELL"
                and shares > 0
            ):

                execution_price = analyzer.calculate_execution_price(
                    current_open,
                    "SELL"
                )

                commission = analyzer.calculate_commission(
                    shares,
                    execution_price
                )

                slippage = abs(
                    execution_price - current_open
                ) * shares

                trade_value = shares * execution_price

                cash += trade_value - commission

                total_commission += commission
                total_slippage += slippage

                sell_count += 1

                shares = 0.0

    # --------------------------------------------------------
    # 6.3. TONG HOP CHI PHI
    # --------------------------------------------------------

    total_orders = buy_count + sell_count

    total_cost = (
        total_commission + total_slippage
    )

    return {
        "Buy Orders": buy_count,
        "Sell Orders": sell_count,
        "Total Orders": total_orders,
        "Total Commission ($)": total_commission,
        "Total Slippage Cost ($)": total_slippage,
        "Total Trading Cost ($)": total_cost,
        "Trading Cost / Initial Capital (%)": (
            total_cost / initial_capital * 100
        )
    }


# ============================================================
# 7. CHAY MOT KICH BAN CHI PHI
# ============================================================

def run_cost_scenario(
    symbol,
    test_data,
    signals,
    scenario
):

    analyzer = CostAnalyzer(
        TradingCostConfig(
            commission_rate=scenario["Commission"],
            slippage_rate=scenario["Slippage"]
        )
    )

    results = []

    # --------------------------------------------------------
    # 7.1. CAC CHIEN LUOC MA / RSI
    # --------------------------------------------------------

    for strategy in STRATEGIES:

        if strategy == "BUY_AND_HOLD":
            continue

        temp = (
            test_data.copy()
            .reset_index(drop=True)
        )

        temp["Strategy_Signal"] = (
            signals[strategy].reset_index(drop=True)
        )

        backtest_data = run_backtest(
            data=temp,
            signal_column="Strategy_Signal",
            initial_capital=INITIAL_CAPITAL,
            cost_analyzer=analyzer
        )

        metrics = calculate_performance(
            backtest_data
        )

        trade_stats = calculate_trade_statistics(
            data=temp,
            signal=temp["Strategy_Signal"],
            analyzer=analyzer,
            initial_capital=INITIAL_CAPITAL,
            buy_and_hold=False
        )

        row = {
            "Symbol": symbol,
            "Strategy": strategy,
            "Scenario": scenario["Scenario"],
            "Commission (%)": scenario["Commission"] * 100,
            "Slippage (%)": scenario["Slippage"] * 100,
            "Initial Capital": INITIAL_CAPITAL
        }

        row.update(metrics)
        row.update(trade_stats)

        results.append(row)

    # --------------------------------------------------------
    # 7.2. BUY AND HOLD
    # --------------------------------------------------------

    buy_hold_input = (
        test_data.copy()
        .reset_index(drop=True)
    )

    buy_hold_data = run_buy_and_hold(
        data=buy_hold_input,
        initial_capital=INITIAL_CAPITAL,
        cost_analyzer=analyzer
    )

    buy_hold_metrics = calculate_performance(
        buy_hold_data
    )

    buy_hold_stats = calculate_trade_statistics(
        data=buy_hold_input,
        signal=None,
        analyzer=analyzer,
        initial_capital=INITIAL_CAPITAL,
        buy_and_hold=True
    )

    row = {
        "Symbol": symbol,
        "Strategy": "BUY_AND_HOLD",
        "Scenario": scenario["Scenario"],
        "Commission (%)": scenario["Commission"] * 100,
        "Slippage (%)": scenario["Slippage"] * 100,
        "Initial Capital": INITIAL_CAPITAL
    }

    row.update(buy_hold_metrics)
    row.update(buy_hold_stats)

    results.append(row)

    return results


# ============================================================
# 8. PHAN TICH TOAN BO CAC KICH BAN
# ============================================================

def analyze_cost_sensitivity():

    params_df = load_selected_parameters()

    all_results = []

    total_runs = (
        len(SYMBOLS)
        * len(STRATEGIES)
        * len(COST_SCENARIOS)
    )

    completed_runs = 0

    print("\n==========================================")
    print("TRANSACTION COST SENSITIVITY ANALYSIS")
    print("==========================================")

    print(f"So co phieu: {len(SYMBOLS)}")
    print(f"So chien luoc: {len(STRATEGIES)}")
    print(f"So kich ban chi phi: {len(COST_SCENARIOS)}")
    print(f"Tong so backtest: {total_runs}")

    for symbol in SYMBOLS:

        print("\n------------------------------------------")
        print(f"DANG XU LY: {symbol}")
        print("------------------------------------------")

        selected_parameters = get_symbol_parameters(
            params_df,
            symbol
        )

        data, train, test = prepare_test_data(symbol)

        print(
            f"Train: {len(train)} sessions | "
            f"Test: {len(test)} sessions"
        )

        signals = build_test_signals(
            data,
            test,
            selected_parameters
        )

        for scenario in COST_SCENARIOS:

            print(
                f"\nScenario: {scenario['Scenario']} "
                f"| Commission: "
                f"{scenario['Commission'] * 100:.2f}% "
                f"| Slippage: "
                f"{scenario['Slippage'] * 100:.2f}%"
            )

            scenario_results = run_cost_scenario(
                symbol=symbol,
                test_data=test,
                signals=signals,
                scenario=scenario
            )

            all_results.extend(scenario_results)

            completed_runs += len(STRATEGIES)

            print(
                f"Hoan thanh: {completed_runs}/{total_runs}"
            )

    return pd.DataFrame(all_results)


# ============================================================
# 9. XAC DINH COT TOTAL RETURN
# ============================================================

def get_return_column(results):

    candidates = [
        "Total Return (%)",
        "Total Return",
        "total_return"
    ]

    for col in candidates:
        if col in results.columns:
            return col

    raise ValueError(
        "Khong tim thay cot Total Return. "
        f"Cac cot hien co: {list(results.columns)}"
    )


# ============================================================
# 10. TAO BANG TONG HOP TOTAL RETURN
# ============================================================

def create_cost_summary(results):

    return_column = get_return_column(results)

    summary = results.pivot_table(
        index=["Symbol", "Strategy"],
        columns="Scenario",
        values=return_column,
        aggfunc="first"
    ).reset_index()

    summary.columns.name = None

    scenario_columns = [
        "No Costs",
        "Low Costs",
        "Base Costs",
        "High Costs",
        "Very High Costs"
    ]

    for col in scenario_columns:

        if col not in summary.columns:
            summary[col] = pd.NA

    summary["Return Reduction: No to Base"] = (
        summary["No Costs"] - summary["Base Costs"]
    )

    summary["Return Reduction: No to Very High"] = (
        summary["No Costs"] - summary["Very High Costs"]
    )

    return summary


# ============================================================
# 11. SO SANH CAC CHI SO HIEU SUAT
# ============================================================

def create_performance_comparison(results):

    # Ho tro ca ten cot cu va ten cot hien tai.
    metric_candidates = [
        "Total Return (%)",
        "CAGR (%)",
        "Volatility (%)",
        "Sharpe Ratio",
        "Sharpe",
        "Maximum Drawdown (%)",
        "Max Drawdown (%)",
        "Return / MaxDD",
        "Return/MaxDD",
        "Avg Capital Utilization (%)",
        "Utilization (%)"
    ]

    available_metrics = [
        col for col in metric_candidates
        if col in results.columns
    ]

    if not available_metrics:
        raise ValueError(
            "Khong tim thay cot hieu suat de so sanh."
        )

    comparison_frames = []

    for scenario_name in [
        "No Costs",
        "Base Costs",
        "Very High Costs"
    ]:

        temp = results[
            results["Scenario"] == scenario_name
        ][
            ["Symbol", "Strategy"] + available_metrics
        ].copy()

        temp = temp.rename(
            columns={
                col: f"{col} - {scenario_name}"
                for col in available_metrics
            }
        )

        comparison_frames.append(temp)

    comparison = comparison_frames[0]

    for frame in comparison_frames[1:]:

        comparison = comparison.merge(
            frame,
            on=["Symbol", "Strategy"],
            how="inner"
        )

    for metric in available_metrics:

        comparison[
            f"{metric} Change: No to Base"
        ] = (
            comparison[f"{metric} - Base Costs"]
            - comparison[f"{metric} - No Costs"]
        )

        comparison[
            f"{metric} Change: No to Very High"
        ] = (
            comparison[f"{metric} - Very High Costs"]
            - comparison[f"{metric} - No Costs"]
        )

    return comparison


# ============================================================
# 12. TONG HOP TRUNG BINH THEO CHIEN LUOC
# ============================================================

def create_cross_symbol_summary(results):

    numeric_columns = results.select_dtypes(
        include="number"
    ).columns.tolist()

    excluded = [
        "Commission (%)",
        "Slippage (%)",
        "Initial Capital"
    ]

    metric_columns = [
        col for col in numeric_columns
        if col not in excluded
    ]

    summary = (
        results.groupby(
            ["Strategy", "Scenario"],
            as_index=False
        )[metric_columns]
        .mean()
    )

    return summary


# ============================================================
# 13. KIEM TRA CHAT LUONG DU LIEU
# ============================================================

def validate_results(results):

    expected_rows = (
        len(SYMBOLS)
        * len(STRATEGIES)
        * len(COST_SCENARIOS)
    )

    if len(results) != expected_rows:
        raise ValueError(
            f"So dong ket qua khong dung. "
            f"Ky vong {expected_rows}, "
            f"thuc te {len(results)}."
        )

    required_columns = [
        "Symbol",
        "Strategy",
        "Scenario",
        "Total Orders",
        "Buy Orders",
        "Sell Orders",
        "Total Commission ($)",
        "Total Slippage Cost ($)",
        "Total Trading Cost ($)"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in results.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Ket qua thieu cac cot: {missing_columns}"
        )

    duplicate_count = results.duplicated(
        subset=["Symbol", "Strategy", "Scenario"]
    ).sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Phat hien {duplicate_count} dong trung lap."
        )

    if results["Total Return (%)"].isna().any():
        raise ValueError(
            "Phat hien Total Return bi thieu."
        )

    cost_columns = [
        "Total Commission ($)",
        "Total Slippage Cost ($)",
        "Total Trading Cost ($)"
    ]

    for col in cost_columns:

        if results[col].isna().any():
            raise ValueError(
                f"Phat hien gia tri thieu trong cot {col}."
            )

    return True


# ============================================================
# 14. LUU KET QUA
# ============================================================

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = analyze_cost_sensitivity()

    if results.empty:
        raise ValueError(
            "Khong co ket qua backtest."
        )

    # Kiem tra du lieu truoc khi luu.
    validate_results(results)

    # --------------------------------------------------------
    # 14.1. BANG CHI TIET
    # --------------------------------------------------------

    results_path = (
        RESULT_DIR / "cost_sensitivity_results.csv"
    )

    results.to_csv(
        results_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 14.2. BANG TONG HOP TOTAL RETURN
    # --------------------------------------------------------

    summary = create_cost_summary(results)

    summary_path = (
        RESULT_DIR / "cost_sensitivity_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 14.3. SO SANH CAC CHI SO HIEU SUAT
    # --------------------------------------------------------

    comparison = create_performance_comparison(
        results
    )

    comparison_path = (
        RESULT_DIR / "cost_sensitivity_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 14.4. TRUNG BINH 5 CO PHIEU
    # --------------------------------------------------------

    cross_symbol = create_cross_symbol_summary(
        results
    )

    cross_symbol_path = (
        RESULT_DIR / "cost_sensitivity_cross_symbol.csv"
    )

    cross_symbol.to_csv(
        cross_symbol_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 14.5. IN KET QUA
    # --------------------------------------------------------

    print("\n==========================================")
    print("HOAN THANH COST SENSITIVITY ANALYSIS")
    print("==========================================")

    print(f"Tong so dong ket qua: {len(results)}")

    print("\n1. KET QUA CHI TIET")
    print(results_path)

    print("\n2. BANG TONG HOP TOTAL RETURN")
    print(summary_path)

    print("\n3. SO SANH CAC CHI SO HIEU SUAT")
    print(comparison_path)

    print("\n4. TRUNG BINH 5 CO PHIEU")
    print(cross_symbol_path)

    print("\n==========================================")
    print("KIEM TRA SO LUONG KET QUA")
    print("==========================================")

    print(
        results.groupby(
            ["Symbol", "Scenario"]
        ).size()
    )

    print("\n==========================================")
    print("THONG KE GIAO DICH")
    print("==========================================")

    trade_summary_columns = [
        "Symbol",
        "Strategy",
        "Scenario",
        "Buy Orders",
        "Sell Orders",
        "Total Orders",
        "Total Trading Cost ($)"
    ]

    print(
        results[trade_summary_columns].head(20).to_string(
            index=False
        )
    )

    print("\n==========================================")
    print("TRUNG BINH THEO CHIEN LUOC VA KICH BAN")
    print("==========================================")

    print(cross_symbol.to_string(index=False))

    print("\n==========================================")
    print("KIEM TRA HOAN TAT")
    print("==========================================")

    print("150 ket qua: DAT")
    print("Khong co dong trung lap: DAT")
    print("Thong ke giao dich: DA BO SUNG")
    print("Da luu 4 file CSV.")


if __name__ == "__main__":
    main()
