
import os
import pandas as pd
import numpy as np

EQUITY_FILE = "results/equity_curve.csv"
REPORT_FILE = "results/performance_report.csv"

TRADING_DAYS = 252


def main():
    if not os.path.exists(EQUITY_FILE):
        print("Chua co equity_curve.csv. Hay chay bot.py truoc.")
        return

    # Doc du lieu
    df = pd.read_csv(EQUITY_FILE)

    required_columns = {"timestamp_utc", "equity"}

    if not required_columns.issubset(df.columns):
        print("File equity_curve.csv thieu cot bat buoc.")
        return

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True,
        errors="coerce"
    )

    df["equity"] = pd.to_numeric(
        df["equity"],
        errors="coerce"
    )

    # Loai bo du lieu khong hop le
    df = df.dropna(subset=["timestamp_utc", "equity"])
    df = df[df["equity"] > 0]

    # Sap xep theo thoi gian va loai bo moc trung lap
    df = (
        df.sort_values("timestamp_utc")
        .drop_duplicates(subset=["timestamp_utc"], keep="last")
        .reset_index(drop=True)
    )

    equity = df["equity"]

    if len(equity) < 2:
        print("Can it nhat 2 moc equity hop le.")
        return

    # Tinh loi nhuan giua cac moc quan sat
    returns = equity.pct_change().dropna()

    starting_equity = equity.iloc[0]
    ending_equity = equity.iloc[-1]

    total_return = ending_equity / starting_equity - 1

    # Maximum Drawdown
    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    maximum_drawdown = drawdown.min()

    # Sharpe Ratio:
    # Chi tinh khi co it nhat 2 loi nhuan theo ngay
    sharpe_ratio = np.nan

    if len(returns) >= 2:
        daily_std = returns.std(ddof=1)

        if daily_std > 0:
            sharpe_ratio = (
                returns.mean() / daily_std
            ) * np.sqrt(TRADING_DAYS)

    # Return / Maximum Drawdown
    return_to_max_drawdown = np.nan

    if maximum_drawdown < 0:
        return_to_max_drawdown = (
            total_return / abs(maximum_drawdown)
        )

    report = {
        "starting_equity": starting_equity,
        "ending_equity": ending_equity,
        "total_return_pct": total_return * 100,
        "sharpe_ratio_estimate": sharpe_ratio,
        "maximum_drawdown_pct": maximum_drawdown * 100,
        "return_to_max_drawdown": return_to_max_drawdown,
        "observations": len(equity),
        "return_observations": len(returns)
    }

    os.makedirs("results", exist_ok=True)

    pd.DataFrame([report]).to_csv(
        REPORT_FILE,
        index=False
    )

    print("\n========== PERFORMANCE REPORT ==========")
    print(pd.Series(report).to_string())

    print("\nGhi bao cao tai:", REPORT_FILE)

    if len(returns) < 2:
        print(
            "\nCANH BAO: Chua du du lieu de uoc tinh Sharpe Ratio."
        )

    if maximum_drawdown == 0:
        print(
            "CANH BAO: Chua ghi nhan drawdown; "
            "Return/Max Drawdown khong xac dinh."
        )


if __name__ == "__main__":
    main()
