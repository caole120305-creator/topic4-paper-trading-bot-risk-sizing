
import sys
from pathlib import Path
from itertools import product

import pandas as pd

# ==========================================
# 1. DUONG DAN VA IMPORT
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]
RESULT_DIR = BASE_DIR / "results"

sys.path.insert(0, str(BASE_DIR))

from src.backtest import (
    load_data,
    run_backtest,
    run_buy_and_hold,
    INITIAL_CAPITAL,
    NO_COST_ANALYZER,
    WITH_COST_ANALYZER
)

from src.analysis.performance import calculate_performance
from src.analysis.trade_analysis import analyze_trades

from src.indicators.rsi import (
    calculate_cutler_rsi,
    calculate_wilder_rsi
)


# ==========================================
# 2. CAU HINH NGHIEN CUU
# ==========================================

# Danh sach 5 ma co phieu nghien cuu
SYMBOLS = ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]

# False: khong tinh chi phi giao dich
# True: co tinh chi phi giao dich
USE_COST = False

COST_ANALYZER = (
    WITH_COST_ANALYZER
    if USE_COST
    else NO_COST_ANALYZER
)

SUFFIX = "_with_costs" if USE_COST else ""

# Cac bo tham so MA
MA_SHORT_PERIODS = [10, 20, 30]
MA_LONG_PERIODS = [40, 50, 100]

# Cac bo tham so RSI
RSI_PERIODS = [10, 14, 21]
RSI_BUY_LEVELS = [25, 30, 35]
RSI_SELL_LEVELS = [65, 70, 75]

# Phuong phap RSI
RSI_METHOD = "Cutler"

# Tham so co dinh theo bai bao
PAPER_PARAMS = {
    "short": 20,
    "long": 50,
    "rsi_period": 14,
    "buy_level": 30,
    "sell_level": 70
}

# Bon chien luoc can toi uu tham so
STRATEGIES = [
    "MA_ONLY",
    "RSI_ONLY",
    "MA_RSI_OR",
    "MA_RSI_AND_STATE"
]


# ==========================================
# 3. TINH TOAN CHI BAO MA VA RSI
# ==========================================

def add_indicators(data):

    result = data.copy()

    # Tinh cac duong MA
    for period in set(MA_SHORT_PERIODS + MA_LONG_PERIODS):

        result[f"MA_{period}"] = (
            result["Close"].rolling(period).mean()
        )

    # Tinh RSI
    all_rsi_periods = set(
        RSI_PERIODS + [PAPER_PARAMS["rsi_period"]]
    )

    for period in all_rsi_periods:

        if RSI_METHOD == "Cutler":

            result[f"RSI_{period}"] = calculate_cutler_rsi(
                result,
                period=period
            )

        else:

            result[f"RSI_{period}"] = calculate_wilder_rsi(
                result,
                period=period
            )

    return result


# ==========================================
# 4. XAY DUNG TIN HIEU GIAO DICH
# ==========================================

def make_ma_signal(data, short_period, long_period):

    short_ma = data[f"MA_{short_period}"]
    long_ma = data[f"MA_{long_period}"]

    signal = pd.Series(
        "HOLD",
        index=data.index,
        dtype="object"
    )

    # BUY khi MA ngan cat len MA dai
    buy = (
        (short_ma > long_ma)
        & (short_ma.shift(1) <= long_ma.shift(1))
    )

    # SELL khi MA ngan cat xuong MA dai
    sell = (
        (short_ma < long_ma)
        & (short_ma.shift(1) >= long_ma.shift(1))
    )

    signal.loc[buy] = "BUY"
    signal.loc[sell] = "SELL"

    return signal


def make_rsi_signal(
    data,
    period,
    buy_level,
    sell_level
):

    rsi = data[f"RSI_{period}"]

    signal = pd.Series(
        "HOLD",
        index=data.index,
        dtype="object"
    )

    # RSI qua ban
    signal.loc[rsi < buy_level] = "BUY"

    # RSI qua mua
    signal.loc[rsi > sell_level] = "SELL"

    return signal


def make_or_signal(ma_signal, rsi_signal):
    """
    OR:
    Chi can mot trong hai chi bao phat tin hieu.

    Neu MA va RSI phat tin hieu trai nguoc
    trong cung phien thi khong giao dich.
    """

    signal = pd.Series(
        "HOLD",
        index=ma_signal.index,
        dtype="object"
    )

    buy = (
        ((ma_signal == "BUY") & (rsi_signal != "SELL"))
        |
        ((rsi_signal == "BUY") & (ma_signal != "SELL"))
    )

    sell = (
        ((ma_signal == "SELL") & (rsi_signal != "BUY"))
        |
        ((rsi_signal == "SELL") & (ma_signal != "BUY"))
    )

    signal.loc[buy] = "BUY"
    signal.loc[sell] = "SELL"

    return signal


def make_and_state_signal(
    data,
    short_period,
    long_period,
    rsi_period,
    buy_level,
    sell_level
):
    """
    AND-State:

    BUY:
    MA ngan > MA dai va RSI < nguong mua.

    SELL:
    MA ngan < MA dai va RSI > nguong ban.
    """

    short_ma = data[f"MA_{short_period}"]
    long_ma = data[f"MA_{long_period}"]
    rsi = data[f"RSI_{rsi_period}"]

    signal = pd.Series(
        "HOLD",
        index=data.index,
        dtype="object"
    )

    buy = (
        (short_ma > long_ma)
        & (rsi < buy_level)
    )

    sell = (
        (short_ma < long_ma)
        & (rsi > sell_level)
    )

    signal.loc[buy] = "BUY"
    signal.loc[sell] = "SELL"

    return signal


def build_signal(data, strategy_name, config):
    """
    Ham tao tin hieu chung cho cac chien luoc.
    """

    if strategy_name == "MA_ONLY":

        return make_ma_signal(
            data,
            config["short"],
            config["long"]
        )

    rsi_signal = make_rsi_signal(
        data,
        config["rsi_period"],
        config["buy_level"],
        config["sell_level"]
    )

    if strategy_name == "RSI_ONLY":

        return rsi_signal

    ma_signal = make_ma_signal(
        data,
        config["short"],
        config["long"]
    )

    if strategy_name == "MA_RSI_OR":

        return make_or_signal(
            ma_signal,
            rsi_signal
        )

    if strategy_name == "MA_RSI_AND_STATE":

        return make_and_state_signal(
            data,
            config["short"],
            config["long"],
            config["rsi_period"],
            config["buy_level"],
            config["sell_level"]
        )

    raise ValueError(
        f"Strategy khong hop le: {strategy_name}"
    )


# ==========================================
# 5. CHIA DU LIEU TRAIN VA TEST
# ==========================================

def split_train_test(data):

    train = data[
        data["Date"].dt.year <= 2022
    ].copy()

    test = data[
        data["Date"].dt.year >= 2023
    ].copy()

    if train.empty:
        raise ValueError("Khong co du lieu Train.")

    if test.empty:
        raise ValueError("Khong co du lieu Test.")

    return train, test


# ==========================================
# 6. BACKTEST VA TINH CHI TIEU
# ==========================================

def evaluate_metrics_only(data, signal):
    """
    Danh gia hieu qua trong qua trinh toi uu.
    Khong tinh trade metrics de tang toc do.
    """

    temp = data.copy().reset_index(drop=True)

    temp["Strategy_Signal"] = (
        signal.loc[data.index].reset_index(drop=True)
    )

    backtest_data = run_backtest(
        data=temp,
        signal_column="Strategy_Signal",
        initial_capital=INITIAL_CAPITAL,
        cost_analyzer=COST_ANALYZER
    )

    metrics = calculate_performance(
        backtest_data,
        INITIAL_CAPITAL
    )

    return metrics, backtest_data


def evaluate(data, signal):
    """
    Danh gia day du hieu qua va thong ke giao dich.
    """

    temp = data.copy().reset_index(drop=True)

    temp["Strategy_Signal"] = (
        signal.loc[data.index].reset_index(drop=True)
    )

    backtest_data = run_backtest(
        data=temp,
        signal_column="Strategy_Signal",
        initial_capital=INITIAL_CAPITAL,
        cost_analyzer=COST_ANALYZER
    )

    metrics = calculate_performance(
        backtest_data,
        INITIAL_CAPITAL
    )

    # Them thong ke giao dich
    try:

        _, trade_metrics = analyze_trades(
            temp,
            "Strategy_Signal",
            INITIAL_CAPITAL,
            COST_ANALYZER
        )

        metrics.update(trade_metrics)

    except Exception as error:

        print(
            "Canh bao: khong tinh duoc trade metrics:",
            error
        )

    return metrics, backtest_data


def evaluate_buy_hold(data):

    temp = data.copy().reset_index(drop=True)

    backtest_data = run_buy_and_hold(
        temp,
        initial_capital=INITIAL_CAPITAL,
        cost_analyzer=COST_ANALYZER
    )

    metrics = calculate_performance(
        backtest_data,
        INITIAL_CAPITAL
    )

    return metrics, backtest_data


# ==========================================
# 7. TAO CAC BO THAM SO
# ==========================================

def make_configurations(strategy_name):

    configs = []

    if strategy_name == "MA_ONLY":

        for short, long in product(
            MA_SHORT_PERIODS,
            MA_LONG_PERIODS
        ):

            if short < long:

                configs.append({
                    "short": short,
                    "long": long
                })

    elif strategy_name == "RSI_ONLY":

        for period, buy, sell in product(
            RSI_PERIODS,
            RSI_BUY_LEVELS,
            RSI_SELL_LEVELS
        ):

            if buy < sell:

                configs.append({
                    "rsi_period": period,
                    "buy_level": buy,
                    "sell_level": sell
                })

    else:

        for short, long, period, buy, sell in product(
            MA_SHORT_PERIODS,
            MA_LONG_PERIODS,
            RSI_PERIODS,
            RSI_BUY_LEVELS,
            RSI_SELL_LEVELS
        ):

            if short < long and buy < sell:

                configs.append({
                    "short": short,
                    "long": long,
                    "rsi_period": period,
                    "buy_level": buy,
                    "sell_level": sell
                })

    return configs


# ==========================================
# 8. LUA CHON THAM SO TOT NHAT
# ==========================================

def is_better(candidate, best):

    if best is None:
        return True

    candidate_sharpe = candidate["metrics"].get(
        "Sharpe Ratio",
        float("-inf")
    )

    best_sharpe = best["metrics"].get(
        "Sharpe Ratio",
        float("-inf")
    )

    if pd.isna(candidate_sharpe):
        candidate_sharpe = float("-inf")

    if pd.isna(best_sharpe):
        best_sharpe = float("-inf")

    # Uu tien Sharpe Ratio cao hon
    if candidate_sharpe > best_sharpe:
        return True

    # Neu Sharpe bang nhau, uu tien Total Return cao hon
    if candidate_sharpe == best_sharpe:

        candidate_return = candidate["metrics"].get(
            "Total Return (%)",
            float("-inf")
        )

        best_return = best["metrics"].get(
            "Total Return (%)",
            float("-inf")
        )

        if pd.isna(candidate_return):
            candidate_return = float("-inf")

        if pd.isna(best_return):
            best_return = float("-inf")

        return candidate_return > best_return

    return False


def optimize_strategy(train, full_data, strategy_name):

    best = None

    configs = make_configurations(strategy_name)

    print(
        f"  Toi uu {strategy_name}: "
        f"{len(configs)} cau hinh"
    )

    for config in configs:

        full_signal = build_signal(
            full_data,
            strategy_name,
            config
        )

        # Chi su dung du lieu Train de chon tham so
        metrics, _ = evaluate_metrics_only(
            train,
            full_signal
        )

        candidate = {
            "strategy": strategy_name,
            "label": strategy_name,
            "parameters": config,
            "n_configs": len(configs),
            "metrics": metrics
        }

        if is_better(candidate, best):
            best = candidate

    if best is None:
        raise ValueError(
            f"Khong tim duoc tham so cho {strategy_name}"
        )

    return best


# ==========================================
# 9. CHAY KIEM DINH AAPL
# ==========================================

def run_symbol(symbol):

    print("\n" + "=" * 60)
    print("MA CO PHIEU:", symbol)
    print("=" * 60)

    # Doc du lieu va tinh chi bao
    raw_data = load_data(symbol)

    if raw_data.empty:
        raise ValueError(
            f"Khong co du lieu cho ma {symbol}"
        )

    data = add_indicators(raw_data).reset_index(drop=True)

    # Chia Train va Test
    train, test = split_train_test(data)

    print("Tong so phien:", len(data))
    print("TRAIN:", len(train), "phien")
    print("TEST:", len(test), "phien")

    print(
        "Giai doan:",
        data["Date"].min(),
        "den",
        data["Date"].max()
    )

    # --------------------------------------
    # Toi uu tham so tren Train
    # --------------------------------------

    best_models = []

    for name in STRATEGIES:

        best = optimize_strategy(
            train,
            data,
            name
        )

        best_models.append(best)

        print(
            "BEST",
            name,
            best["parameters"],
            "| Train Sharpe:",
            round(
                best["metrics"]["Sharpe Ratio"],
                4
            )
        )

    # Them OR_PAPER voi tham so co dinh
    paper_model = {
        "strategy": "MA_RSI_OR",
        "label": "OR_PAPER",
        "parameters": dict(PAPER_PARAMS),
        "n_configs": 1,
        "metrics": {}
    }

    best_models.append(paper_model)

    # --------------------------------------
    # Luu tham so duoc chon
    # --------------------------------------

    param_rows = []

    for best in best_models:

        param_rows.append({
            "Symbol": symbol,
            "Strategy": best["label"],
            "N configs": best["n_configs"],
            **best["parameters"],
            "Train Sharpe": best["metrics"].get(
                "Sharpe Ratio"
            ),
            "Train Return (%)": best["metrics"].get(
                "Total Return (%)"
            )
        })

    # --------------------------------------
    # Danh gia Train va Test
    # --------------------------------------

    result_rows = []
    curves = {}

    periods = [
        ("Train", train),
        ("Test", test)
    ]

    for period_name, period_data in periods:

        print(
            f"\nDANG DANH GIA {period_name}..."
        )

        for best in best_models:

            full_signal = build_signal(
                data,
                best["strategy"],
                best["parameters"]
            )

            period_signal = full_signal.loc[
                period_data.index
            ]

            metrics, backtest_data = evaluate(
                period_data,
                period_signal
            )

            result_rows.append({
                "Symbol": symbol,
                "Period": period_name,
                "Strategy": best["label"],
                "Parameters": str(best["parameters"]),
                **metrics
            })

            curves[(period_name, best["label"])] = (
                backtest_data.set_index("Date")["Equity"]
            )

        # Buy and Hold
        bh_metrics, bh_data = evaluate_buy_hold(
            period_data
        )

        result_rows.append({
            "Symbol": symbol,
            "Period": period_name,
            "Strategy": "BUY_AND_HOLD",
            "Parameters": "Buy first session Close",
            **bh_metrics
        })

        curves[(period_name, "BUY_AND_HOLD")] = (
            bh_data.set_index("Date")["Equity"]
        )

    return param_rows, result_rows, curves


# ==========================================
# 10. LUU DU LIEU DUONG VON AAPL
# ==========================================

def save_equity_curves(curves, symbol):

    # Chi lay duong von trong Test
    test_curves = {
        label: series
        for (period, label), series in curves.items()
        if period == "Test"
    }

    if not test_curves:
        raise ValueError(
            "Khong co duong von Test de luu."
        )

    equity_df = pd.concat(
        [
            series.rename(label)
            for label, series in test_curves.items()
        ],
        axis=1
    )

    # Luu ten file theo ma co phieu
    equity_df.to_csv(
        RESULT_DIR
        / f"five_strategy_test_equity_{symbol}{SUFFIX}.csv"
    )

    # Giu ten file cu de tuong thich voi script ve bieu do
    if symbol == "AAPL":

        equity_df.to_csv(
            RESULT_DIR
            / f"five_strategy_test_equity{SUFFIX}.csv"
        )

    return equity_df



# ==========================================
# 11. CHUONG TRINH CHINH - 5 MA CO PHIEU
# ==========================================

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("KIEM DINH 5 CHIEN LUOC GIAO DICH - 5 MA CO PHIEU")
    print("DANH SACH:", SYMBOLS)
    print(
        "CHI PHI GIAO DICH:",
        "CO" if USE_COST else "KHONG"
    )
    print("RSI METHOD:", RSI_METHOD)
    print("=" * 70)

    all_params = []
    all_rows = []
    successful_symbols = []
    failed_symbols = []

    # --------------------------------------
    # CHAY LAN LUOT TUNG MA CO PHIEU
    # --------------------------------------

    for symbol in SYMBOLS:

        try:
            params, rows, curves = run_symbol(symbol)

            all_params.extend(params)
            all_rows.extend(rows)

            # Luu duong von Test rieng cho tung ma
            equity_df = save_equity_curves(
                curves,
                symbol
            )

            # Luu ket qua rieng tung ma
            symbol_perf = pd.DataFrame(rows)
            symbol_params = pd.DataFrame(params)

            symbol_perf.to_csv(
                RESULT_DIR /
                f"five_strategy_train_test_{symbol}{SUFFIX}.csv",
                index=False
            )

            symbol_params.to_csv(
                RESULT_DIR /
                f"five_strategy_parameters_{symbol}{SUFFIX}.csv",
                index=False
            )

            successful_symbols.append(symbol)

            print("\nHOAN THANH:", symbol)
            print("So ket qua:", len(rows))
            print("So bo tham so:", len(params))
            print("So duong von:", len(equity_df.columns))

        except Exception as error:

            failed_symbols.append({
                "Symbol": symbol,
                "Error": str(error)
            })

            print("\nLOI KHI XU LY:", symbol)
            print("CHI TIET:", error)

    # --------------------------------------
    # KIEM TRA KET QUA
    # --------------------------------------

    if not all_rows:
        raise RuntimeError(
            "Khong co ma co phieu nao chay thanh cong."
        )

    params_df = pd.DataFrame(all_params)
    perf_df = pd.DataFrame(all_rows)

    # --------------------------------------
    # SAP XEP KET QUA
    # --------------------------------------

    params_df = params_df.sort_values(
        ["Symbol", "Strategy"]
    ).reset_index(drop=True)

    perf_df = perf_df.sort_values(
        ["Symbol", "Period", "Strategy"]
    ).reset_index(drop=True)

    # --------------------------------------
    # LUU THAM SO DUOC CHON
    # --------------------------------------

    params_path = (
        RESULT_DIR /
        f"five_strategy_selected_parameters{SUFFIX}.csv"
    )

    params_df.to_csv(
        params_path,
        index=False
    )

    # --------------------------------------
    # LUU KET QUA TRAIN VA TEST
    # --------------------------------------

    perf_path = (
        RESULT_DIR /
        f"five_strategy_train_test{SUFFIX}.csv"
    )

    perf_df.to_csv(
        perf_path,
        index=False
    )

    # --------------------------------------
    # TAO BANG TONG HOP 5 MA
    # --------------------------------------

    summary_metrics = [
        "Total Return (%)",
        "CAGR (%)",
        "Volatility (%)",
        "Sharpe Ratio",
        "Maximum Drawdown (%)",
        "Number of Trades",
        "Win Rate (%)",
        "Profit Factor"
    ]

    available_metrics = [
        col for col in summary_metrics
        if col in perf_df.columns
    ]

    summary_rows = []

    for (period, strategy), group in perf_df.groupby(
        ["Period", "Strategy"]
    ):

        row = {
            "Period": period,
            "Strategy": strategy,
            "Number of Symbols": group["Symbol"].nunique()
        }

        for metric in available_metrics:

            values = pd.to_numeric(
                group[metric],
                errors="coerce"
            )

            row[f"{metric} - Mean"] = values.mean()
            row[f"{metric} - Median"] = values.median()
            row[f"{metric} - Std"] = values.std()

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    summary_path = (
        RESULT_DIR /
        f"five_strategy_cross_symbol_summary{SUFFIX}.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # --------------------------------------
    # LUU DANH SACH MA THAT BAI
    # --------------------------------------

    if failed_symbols:

        failed_df = pd.DataFrame(failed_symbols)

        failed_path = (
            RESULT_DIR /
            f"five_strategy_failed_symbols{SUFFIX}.csv"
        )

        failed_df.to_csv(
            failed_path,
            index=False
        )

    # ======================================
    # HIEN THI KET QUA
    # ======================================

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)

    print("\n" + "=" * 70)
    print("KET QUA CHAY DU LIEU")
    print("=" * 70)

    print("Thanh cong:", successful_symbols)
    print("That bai:", [x["Symbol"] for x in failed_symbols])

    print("\n" + "=" * 70)
    print("THAM SO DUOC LUA CHON TREN TRAIN")
    print("=" * 70)

    print(
        params_df.to_string(index=False)
    )

    display_columns = [
        "Symbol",
        "Period",
        "Strategy",
        "Total Return (%)",
        "CAGR (%)",
        "Volatility (%)",
        "Sharpe Ratio",
        "Maximum Drawdown (%)"
    ]

    available_columns = [
        col for col in display_columns
        if col in perf_df.columns
    ]

    print("\n" + "=" * 70)
    print("KET QUA KIEM DINH THEO TUNG MA")
    print("=" * 70)

    print(
        perf_df[available_columns].to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("TONG HOP HIỆU QUẢ TRUNG BINH 5 MA")
    print("=" * 70)

    print(
        summary_df.to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("DA HOAN THANH KIEM DINH DA MA")
    print("=" * 70)

    print("\nCAC FILE KET QUA:")
    print(params_path)
    print(perf_path)
    print(summary_path)

    print("\nCAC FILE DUONG VON:")
    for symbol in successful_symbols:
        print(
            RESULT_DIR /
            f"five_strategy_test_equity_{symbol}{SUFFIX}.csv"
        )

    if failed_symbols:
        print("\nCO MA BI LOI. XEM FILE:")
        print(
            RESULT_DIR /
            f"five_strategy_failed_symbols{SUFFIX}.csv"
        )


if __name__ == "__main__":
    main()
