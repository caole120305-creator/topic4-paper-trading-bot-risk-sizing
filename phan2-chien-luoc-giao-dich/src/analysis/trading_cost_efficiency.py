
import pandas as pd
from pathlib import Path

# ============================================================
# 1. DUONG DAN
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
RESULT_DIR = BASE_DIR / "results"

INPUT_PATH = RESULT_DIR / "cost_sensitivity_results.csv"

# ============================================================
# 2. DOC DU LIEU
# ============================================================

def load_data():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Khong tim thay file: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required = [
        "Symbol",
        "Strategy",
        "Scenario",
        "Total Return (%)",
        "Sharpe Ratio",
        "Total Orders",
        "Total Trading Cost ($)",
        "Trading Cost / Initial Capital (%)"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Thieu cac cot: {missing}"
        )

    return df


# ============================================================
# 3. PHAN TICH CHI PHI VA HIEU QUA
# ============================================================

def analyze_efficiency(df):

    base = df[
        df["Scenario"] == "Base Costs"
    ].copy()

    no_cost = df[
        df["Scenario"] == "No Costs"
    ][
        [
            "Symbol",
            "Strategy",
            "Total Return (%)",
            "Sharpe Ratio"
        ]
    ].copy()

    no_cost = no_cost.rename(
        columns={
            "Total Return (%)": "Return No Costs (%)",
            "Sharpe Ratio": "Sharpe No Costs"
        }
    )

    result = base.merge(
        no_cost,
        on=["Symbol", "Strategy"],
        how="inner"
    )

    # Muc sut giam loi nhuan do chi phi
    result["Return Reduction (pp)"] = (
        result["Return No Costs (%)"]
        - result["Total Return (%)"]
    )

    # Chi phi tren moi lenh
    result["Cost per Order ($)"] = (
        result["Total Trading Cost ($)"]
        / result["Total Orders"].replace(0, pd.NA)
    )

    # Chi phi tren mot diem phan tram loi nhuan bi giam
    result["Cost Efficiency"] = (
        result["Return Reduction (pp)"]
        / result["Trading Cost / Initial Capital (%)"].replace(
            0, pd.NA
        )
    )

    return result


# ============================================================
# 4. TONG HOP THEO CHIEN LUOC
# ============================================================

def summarize_strategies(df):

    summary = (
        df.groupby("Strategy", as_index=False)
        .agg(
            Average_Orders=("Total Orders", "mean"),
            Average_Cost=("Total Trading Cost ($)", "mean"),
            Average_Cost_Per_Order=("Cost per Order ($)", "mean"),
            Average_Return_Reduction=("Return Reduction (pp)", "mean"),
            Average_Sharpe_Base=("Sharpe Ratio", "mean"),
            Average_Return_Base=("Total Return (%)", "mean"),
            Average_Cost_Per_Capital=(
                "Trading Cost / Initial Capital (%)",
                "mean"
            )
        )
    )

    return summary.sort_values(
        "Average_Cost",
        ascending=False
    )


# ============================================================
# 5. XEP HANG MUC DO NHAY CAM CHI PHI
# ============================================================

def analyze_cost_sensitivity(df):

    pivot = df.pivot_table(
        index=["Symbol", "Strategy"],
        columns="Scenario",
        values="Total Return (%)",
        aggfunc="first"
    ).reset_index()

    pivot["Return Reduction Base (pp)"] = (
        pivot["No Costs"] - pivot["Base Costs"]
    )

    pivot["Return Reduction Very High (pp)"] = (
        pivot["No Costs"] - pivot["Very High Costs"]
    )

    ranking = (
        pivot.groupby("Strategy", as_index=False)
        .agg(
            Average_Base_Reduction=(
                "Return Reduction Base (pp)", "mean"
            ),
            Average_Very_High_Reduction=(
                "Return Reduction Very High (pp)", "mean"
            )
        )
        .sort_values(
            "Average_Very_High_Reduction",
            ascending=False
        )
    )

    return pivot, ranking


# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("\n========================================")
    print("TRADING COST EFFICIENCY ANALYSIS")
    print("========================================")

    df = load_data()

    efficiency = analyze_efficiency(df)

    summary = summarize_strategies(efficiency)

    sensitivity, ranking = analyze_cost_sensitivity(df)

    # Luu ket qua
    efficiency.to_csv(
        RESULT_DIR / "trading_cost_efficiency_by_symbol.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        RESULT_DIR / "trading_cost_efficiency_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    sensitivity.to_csv(
        RESULT_DIR / "trading_cost_sensitivity_by_symbol.csv",
        index=False,
        encoding="utf-8-sig"
    )

    ranking.to_csv(
        RESULT_DIR / "trading_cost_sensitivity_ranking.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n1. HIEU QUA CHI PHI THEO CHIEN LUOC")
    print(summary.to_string(index=False))

    print("\n2. XEP HANG DO NHAY CAM CHI PHI")
    print(ranking.to_string(index=False))

    print("\n3. KET QUA THEO TUNG CO PHIEU")
    print(
        efficiency[
            [
                "Symbol",
                "Strategy",
                "Total Orders",
                "Total Trading Cost ($)",
                "Return Reduction (pp)",
                "Sharpe Ratio"
            ]
        ].to_string(index=False)
    )

    print("\n========================================")
    print("HOAN THANH")
    print("Da luu 4 file CSV.")
    print("========================================")


if __name__ == "__main__":
    main()
