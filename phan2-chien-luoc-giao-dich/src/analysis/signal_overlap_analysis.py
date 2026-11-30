
import sys
from pathlib import Path

import pandas as pd

# ==========================================
# 1. DUONG DAN VA IMPORT
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

RESULT_DIR = BASE_DIR / "results"
SYMBOLS = ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]

from src.backtest import load_data, prepare_data


# ==========================================
# 2. CAU HINH
# ==========================================

WINDOWS = [3, 5]
SIGNAL_TYPES = ["BUY", "SELL", "HOLD"]

RSI_LOW = 30
RSI_HIGH = 70


# ==========================================
# 3. KIEM TRA DU LIEU
# ==========================================

def validate_data(data):

    required_columns = [
        "Date",
        "MA20",
        "MA50",
        "MA_Signal",
        "RSI_Cutler",
        "RSI_Signal"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(f"Thieu cot: {column}")

    if data.empty:
        raise ValueError("Du lieu rong.")

    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values("Date").reset_index(drop=True)

    return data


def safe_pct(value, total):
    return round(value / total * 100, 2) if total else 0


# ==========================================
# 4. THONG KE TIN HIEU MA VA RSI
# ==========================================

def analyze_signal_statistics(data, symbol):

    rows = []

    for column in ["MA_Signal", "RSI_Signal"]:

        counts = data[column].value_counts()

        for signal in SIGNAL_TYPES:

            count = int(counts.get(signal, 0))

            rows.append({
                "Symbol": symbol,
                "Signal_Source": column,
                "Signal_Type": signal,
                "Count": count,
                "Rate_Pct": safe_pct(count, len(data))
            })

    return pd.DataFrame(rows)


# ==========================================
# 5. PHAN TICH GIAO THOA CUNG PHIEN
#    MA CROSSOVER VS RSI STATE
# ==========================================

def analyze_same_day(data, symbol):

    ma_buy = data["MA_Signal"].eq("BUY")
    ma_sell = data["MA_Signal"].eq("SELL")

    rsi_low = data["RSI_Cutler"].lt(RSI_LOW)
    rsi_high = data["RSI_Cutler"].gt(RSI_HIGH)

    valid = data["RSI_Cutler"].notna()

    ma_buy &= valid
    ma_sell &= valid

    agree_buy = ma_buy & rsi_low
    agree_sell = ma_sell & rsi_high

    conflict_buy = ma_buy & rsi_high
    conflict_sell = ma_sell & rsi_low

    total_ma = int((ma_buy | ma_sell).sum())

    agree = int((agree_buy | agree_sell).sum())
    conflict = int((conflict_buy | conflict_sell).sum())
    no_overlap = total_ma - agree - conflict

    return pd.DataFrame([{
        "Symbol": symbol,
        "Total_Sessions": len(data),
        "Total_MA_Events": total_ma,
        "Agree_BUY": int(agree_buy.sum()),
        "Agree_SELL": int(agree_sell.sum()),
        "Conflict_BUY": int(conflict_buy.sum()),
        "Conflict_SELL": int(conflict_sell.sum()),
        "Agree_Total": agree,
        "Conflict_Total": conflict,
        "No_Overlap": no_overlap,
        "Agree_Rate_Pct": safe_pct(agree, total_ma),
        "Conflict_Rate_Pct": safe_pct(conflict, total_ma),
        "No_Overlap_Rate_Pct": safe_pct(no_overlap, total_ma)
    }])


# ==========================================
# 6. PHAN TICH CUA SO +/- 3 VA +/- 5 PHIEN
#
# Phan loai:
# - AGREE_ONLY
# - CONFLICT_ONLY
# - BOTH
# - NO_OVERLAP
# ==========================================

def analyze_window_state(data, symbol):

    results = []

    rsi_low = data["RSI_Cutler"].lt(RSI_LOW).fillna(False)
    rsi_high = data["RSI_Cutler"].gt(RSI_HIGH).fillna(False)

    ma_events = data[
        data["MA_Signal"].isin(["BUY", "SELL"])
    ]

    total_ma = len(ma_events)

    for window in WINDOWS:

        agree_buy = 0
        agree_sell = 0
        conflict_buy = 0
        conflict_sell = 0

        agree_only = 0
        conflict_only = 0
        both = 0
        no_overlap = 0

        for index in ma_events.index:

            ma_signal = data.loc[index, "MA_Signal"]

            start = max(0, index - window)
            end = min(len(data), index + window + 1)

            nearby_low = bool(rsi_low.iloc[start:end].any())
            nearby_high = bool(rsi_high.iloc[start:end].any())

            if ma_signal == "BUY":
                has_agree = nearby_low
                has_conflict = nearby_high

                if has_agree:
                    agree_buy += 1

                if has_conflict:
                    conflict_buy += 1

            else:
                has_agree = nearby_high
                has_conflict = nearby_low

                if has_agree:
                    agree_sell += 1

                if has_conflict:
                    conflict_sell += 1

            # Phan loai doc quyen, khong de mat thong tin
            if has_agree and has_conflict:
                both += 1

            elif has_agree:
                agree_only += 1

            elif has_conflict:
                conflict_only += 1

            else:
                no_overlap += 1

        results.append({
            "Symbol": symbol,
            "Window_Plus_Minus": window,
            "Total_MA_Events": total_ma,

            "Agree_BUY": agree_buy,
            "Agree_SELL": agree_sell,
            "Agree_Any_Total": agree_buy + agree_sell,

            "Conflict_BUY": conflict_buy,
            "Conflict_SELL": conflict_sell,
            "Conflict_Any_Total": conflict_buy + conflict_sell,

            "Agree_Only": agree_only,
            "Conflict_Only": conflict_only,
            "Both_Agree_And_Conflict": both,
            "No_Overlap": no_overlap,

            "Agree_Only_Rate_Pct": safe_pct(agree_only, total_ma),
            "Conflict_Only_Rate_Pct": safe_pct(conflict_only, total_ma),
            "Both_Rate_Pct": safe_pct(both, total_ma),
            "No_Overlap_Rate_Pct": safe_pct(no_overlap, total_ma)
        })

    return pd.DataFrame(results)


# ==========================================
# 7. PHAN TICH TRANG THAI MA + RSI
#
# MA20 > MA50 va RSI < 30
# MA20 < MA50 va RSI > 70
# ==========================================

def analyze_state_combination(data, symbol):

    ma_bullish = data["MA20"] > data["MA50"]
    ma_bearish = data["MA20"] < data["MA50"]

    rsi_low = data["RSI_Cutler"] < RSI_LOW
    rsi_high = data["RSI_Cutler"] > RSI_HIGH

    buy_condition = ma_bullish & rsi_low
    sell_condition = ma_bearish & rsi_high

    valid = (
        data["MA20"].notna()
        & data["MA50"].notna()
        & data["RSI_Cutler"].notna()
    )

    total_valid = int(valid.sum())

    buy_count = int((buy_condition & valid).sum())
    sell_count = int((sell_condition & valid).sum())

    return pd.DataFrame([{
        "Symbol": symbol,
        "Valid_Sessions": total_valid,
        "MA_Bullish_RSI_Oversold": buy_count,
        "MA_Bearish_RSI_Overbought": sell_count,
        "Combined_State_Total": buy_count + sell_count,
        "BUY_State_Rate_Pct": safe_pct(buy_count, total_valid),
        "SELL_State_Rate_Pct": safe_pct(sell_count, total_valid),
        "Combined_State_Rate_Pct": safe_pct(
            buy_count + sell_count, total_valid
        )
    }])


# ==========================================
# 8. TONG HOP 5 MA
# ==========================================

def aggregate_results(
    statistics_df,
    same_day_df,
    windows_df,
    state_df
):

    # Thong ke tin hieu: cong don so lan xuat hien
    statistics_summary = (
        statistics_df
        .groupby(
            ["Signal_Source", "Signal_Type"],
            as_index=False
        )["Count"]
        .sum()
    )

    statistics_summary["Rate_Pct"] = (
        statistics_summary["Count"]
        / statistics_df.groupby("Signal_Source")["Count"]
            .sum().reindex(
                statistics_summary["Signal_Source"]
            ).to_numpy()
        * 100
    ).round(2)

    # Giao thoa cung phien
    same_day_numeric = [
        "Total_Sessions",
        "Total_MA_Events",
        "Agree_BUY",
        "Agree_SELL",
        "Conflict_BUY",
        "Conflict_SELL",
        "Agree_Total",
        "Conflict_Total",
        "No_Overlap"
    ]

    same_day_summary = (
        same_day_df[same_day_numeric]
        .sum()
        .to_frame()
        .T
    )

    same_day_summary.insert(0, "Scope", "ALL_5_SYMBOLS")

    total_events = int(
        same_day_summary.loc[0, "Total_MA_Events"]
    )

    for column, count_column in [
        ("Agree_Rate_Pct", "Agree_Total"),
        ("Conflict_Rate_Pct", "Conflict_Total"),
        ("No_Overlap_Rate_Pct", "No_Overlap")
    ]:
        same_day_summary[column] = safe_pct(
            int(same_day_summary.loc[0, count_column]),
            total_events
        )

    # Cua so
    window_numeric = [
        "Total_MA_Events",
        "Agree_BUY",
        "Agree_SELL",
        "Agree_Any_Total",
        "Conflict_BUY",
        "Conflict_SELL",
        "Conflict_Any_Total",
        "Agree_Only",
        "Conflict_Only",
        "Both_Agree_And_Conflict",
        "No_Overlap"
    ]

    window_summary = (
        windows_df
        .groupby("Window_Plus_Minus")[window_numeric]
        .sum()
        .reset_index()
    )

    for index, row in window_summary.iterrows():

        total = int(row["Total_MA_Events"])

        window_summary.loc[index, "Agree_Only_Rate_Pct"] = safe_pct(
            int(row["Agree_Only"]), total
        )

        window_summary.loc[index, "Conflict_Only_Rate_Pct"] = safe_pct(
            int(row["Conflict_Only"]), total
        )

        window_summary.loc[index, "Both_Rate_Pct"] = safe_pct(
            int(row["Both_Agree_And_Conflict"]), total
        )

        window_summary.loc[index, "No_Overlap_Rate_Pct"] = safe_pct(
            int(row["No_Overlap"]), total
        )

    # Trang thai MA + RSI
    state_numeric = [
        "Valid_Sessions",
        "MA_Bullish_RSI_Oversold",
        "MA_Bearish_RSI_Overbought",
        "Combined_State_Total"
    ]

    state_summary = (
        state_df[state_numeric]
        .sum()
        .to_frame()
        .T
    )

    state_summary.insert(0, "Scope", "ALL_5_SYMBOLS")

    total_valid = int(state_summary.loc[0, "Valid_Sessions"])

    state_summary["BUY_State_Rate_Pct"] = safe_pct(
        int(state_summary.loc[0, "MA_Bullish_RSI_Oversold"]),
        total_valid
    )

    state_summary["SELL_State_Rate_Pct"] = safe_pct(
        int(state_summary.loc[0, "MA_Bearish_RSI_Overbought"]),
        total_valid
    )

    state_summary["Combined_State_Rate_Pct"] = safe_pct(
        int(state_summary.loc[0, "Combined_State_Total"]),
        total_valid
    )

    return (
        statistics_summary,
        same_day_summary,
        window_summary,
        state_summary
    )


# ==========================================
# 9. CHUONG TRINH CHINH
# ==========================================

def main():

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MA - RSI OVERLAP ANALYSIS V3")
    print("PHAN TICH 5 MA CO PHIEU")
    print("=" * 70)

    all_statistics = []
    all_same_day = []
    all_windows = []
    all_states = []

    successful_symbols = []
    failed_symbols = []

    for symbol in SYMBOLS:

        print("\n" + "=" * 60)
        print("DANG PHAN TICH:", symbol)
        print("=" * 60)

        try:

            data = load_data(symbol)
            data = prepare_data(data)
            data = validate_data(data)

            print("Tong so phien:", len(data))
            print("Tu ngay:", data["Date"].min())
            print("Den ngay:", data["Date"].max())

            statistics = analyze_signal_statistics(data, symbol)
            same_day = analyze_same_day(data, symbol)
            windows = analyze_window_state(data, symbol)
            states = analyze_state_combination(data, symbol)

            all_statistics.append(statistics)
            all_same_day.append(same_day)
            all_windows.append(windows)
            all_states.append(states)

            successful_symbols.append(symbol)

            print("\nGIAO THOA CUNG PHIEN:")
            print(same_day.to_string(index=False))

            print("\nGIAO THOA CUA SO:")
            print(windows.to_string(index=False))

            print("\nTRANG THAI MA + RSI:")
            print(states.to_string(index=False))

        except Exception as error:

            failed_symbols.append({
                "Symbol": symbol,
                "Error": str(error)
            })

            print("LOI:", error)

    if not all_statistics:
        raise RuntimeError("Khong co ma nao phan tich thanh cong.")

    statistics_df = pd.concat(all_statistics, ignore_index=True)
    same_day_df = pd.concat(all_same_day, ignore_index=True)
    windows_df = pd.concat(all_windows, ignore_index=True)
    state_df = pd.concat(all_states, ignore_index=True)

    (
        statistics_summary,
        same_day_summary,
        window_summary,
        state_summary
    ) = aggregate_results(
        statistics_df,
        same_day_df,
        windows_df,
        state_df
    )

    # ======================================
    # 10. XUAT CSV
    # ======================================

    statistics_df.to_csv(
        RESULT_DIR / "signal_statistics_v3_by_symbol.csv",
        index=False,
        encoding="utf-8-sig"
    )

    same_day_df.to_csv(
        RESULT_DIR / "signal_overlap_same_day_v3_by_symbol.csv",
        index=False,
        encoding="utf-8-sig"
    )

    windows_df.to_csv(
        RESULT_DIR / "signal_overlap_windows_v3_by_symbol.csv",
        index=False,
        encoding="utf-8-sig"
    )

    state_df.to_csv(
        RESULT_DIR / "signal_state_combination_v3_by_symbol.csv",
        index=False,
        encoding="utf-8-sig"
    )

    statistics_summary.to_csv(
        RESULT_DIR / "signal_statistics_v3_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    same_day_summary.to_csv(
        RESULT_DIR / "signal_overlap_same_day_v3_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    window_summary.to_csv(
        RESULT_DIR / "signal_overlap_windows_v3_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    state_summary.to_csv(
        RESULT_DIR / "signal_state_combination_v3_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    if failed_symbols:

        pd.DataFrame(failed_symbols).to_csv(
            RESULT_DIR / "signal_overlap_failed_symbols.csv",
            index=False,
            encoding="utf-8-sig"
        )

    # ======================================
    # 11. KIEM TRA TINH NHAT QUAN
    # ======================================

    print("\n" + "=" * 70)
    print("KIEM TRA TINH NHAT QUAN")
    print("=" * 70)

    for _, row in windows_df.iterrows():

        classified_total = (
            row["Agree_Only"]
            + row["Conflict_Only"]
            + row["Both_Agree_And_Conflict"]
            + row["No_Overlap"]
        )

        print(
            row["Symbol"],
            "| Window:", row["Window_Plus_Minus"],
            "| MA events:", row["Total_MA_Events"],
            "| Classified:", classified_total
        )

        assert classified_total == row["Total_MA_Events"], (
            f"Loi phan loai tai {row['Symbol']}, "
            f"window {row['Window_Plus_Minus']}"
        )

    print("\n" + "=" * 70)
    print("TONG HOP 5 MA")
    print("=" * 70)

    print("\nTHONG KE TIN HIEU:")
    print(statistics_summary.to_string(index=False))

    print("\nGIAO THOA CUNG PHIEN:")
    print(same_day_summary.to_string(index=False))

    print("\nGIAO THOA CUA SO:")
    print(window_summary.to_string(index=False))

    print("\nTRANG THAI MA + RSI:")
    print(state_summary.to_string(index=False))

    print("\n" + "=" * 70)
    print("KET QUA CHAY")
    print("=" * 70)

    print("Thanh cong:", successful_symbols)
    print("That bai:", [x["Symbol"] for x in failed_symbols])

    print("\nDA XUAT 8 FILE CSV:")
    for filename in [
        "signal_statistics_v3_by_symbol.csv",
        "signal_overlap_same_day_v3_by_symbol.csv",
        "signal_overlap_windows_v3_by_symbol.csv",
        "signal_state_combination_v3_by_symbol.csv",
        "signal_statistics_v3_summary.csv",
        "signal_overlap_same_day_v3_summary.csv",
        "signal_overlap_windows_v3_summary.csv",
        "signal_state_combination_v3_summary.csv"
    ]:
        print(RESULT_DIR / filename)

    print("\nHOAN THANH!")


if __name__ == "__main__":
    main()
