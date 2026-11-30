
import os
import pandas as pd
import matplotlib.pyplot as plt

from config import ORDER_QTY

# Duong dan cac file
SIGNALS_FILE = "results/signals.csv"
DETAIL_FILE = "results/slippage_details.csv"
SUMMARY_FILE = "results/slippage_summary.csv"
CHART_FILE = "results/slippage_comparison.png"

# Cac kich ban slippage mot chieu
SLIPPAGE_SCENARIOS = [0.0, 0.0005, 0.001]


def main():
    print("\n========== SLIPPAGE ANALYSIS ==========")
    print("Phuong phap: Mo phong dua tren tin hieu BUY/SELL")
    print("Che do: KHONG gui lenh giao dich")
    print(f"So luong gia dinh moi tin hieu: {ORDER_QTY} co phieu")

    if not os.path.exists(SIGNALS_FILE):
        print(f"Khong tim thay {SIGNALS_FILE}")
        return

    if ORDER_QTY <= 0:
        print("ORDER_QTY phai lon hon 0.")
        return

    df = pd.read_csv(SIGNALS_FILE)

    required_columns = {
        "timestamp_utc",
        "symbol",
        "signal",
        "close_price"
    }

    if not required_columns.issubset(df.columns):
        print("signals.csv thieu cot bat buoc.")
        print("Cac cot hien co:", list(df.columns))
        return

    if df.empty:
        print("signals.csv chua co du lieu.")
        return

    # Chuan hoa du lieu
    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True,
        errors="coerce"
    )

    df["close_price"] = pd.to_numeric(
        df["close_price"],
        errors="coerce"
    )

    df["signal"] = df["signal"].astype(str).str.upper().str.strip()
    df["symbol"] = df["symbol"].astype(str).str.upper().str.strip()

    df = df.dropna(
        subset=["timestamp_utc", "close_price"]
    )

    df = df[df["close_price"] > 0]

    # Chi lay tin hieu BUY va SELL
    df = df[df["signal"].isin(["BUY", "SELL"])].copy()

    if df.empty:
        print("Khong co tin hieu BUY/SELL de mo phong.")
        return

    # Chuyen timestamp sang ngay giao dich New York
    df["trading_date"] = (
        df["timestamp_utc"]
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y-%m-%d")
    )

    # Moi ma co phieu chi tinh mot tin hieu moi ngay.
    # Neu bot chay nhieu lan, giu tin hieu moi nhat.
    df = (
        df.sort_values("timestamp_utc")
        .drop_duplicates(
            subset=["trading_date", "symbol"],
            keep="last"
        )
        .reset_index(drop=True)
    )

    # Gia tri giao dich gia dinh
    df["assumed_qty"] = ORDER_QTY
    df["reference_notional"] = (
        df["assumed_qty"] * df["close_price"]
    )

    # Luu chi tiet cac tin hieu duoc dua vao mo phong
    df["assumption"] = (
        "Gia dinh moi tin hieu BUY/SELL la mot lenh "
        "mot chieu; chua xac nhan lenh duoc khop"
    )

    df.to_csv(DETAIL_FILE, index=False)

    total_signals = len(df)
    total_notional = df["reference_notional"].sum()

    print("\n========== HYPOTHETICAL SIGNALS ==========")
    print(
        df[
            [
                "trading_date",
                "symbol",
                "signal",
                "close_price",
                "assumed_qty",
                "reference_notional"
            ]
        ].to_string(index=False)
    )

    print("\nSo tin hieu BUY/SELL:", total_signals)
    print(f"Tong gia tri giao dich gia dinh: ${total_notional:,.2f}")

    # Tinh chi phi cho tung kich ban
    rows = []

    for rate in SLIPPAGE_SCENARIOS:
        estimated_cost = total_notional * rate

        rows.append({
            "one_way_slippage_pct": rate * 100,
            "number_of_signals": total_signals,
            "assumed_order_qty": ORDER_QTY,
            "hypothetical_traded_notional": total_notional,
            "estimated_slippage_cost": estimated_cost
        })

    result = pd.DataFrame(rows)

    result.to_csv(SUMMARY_FILE, index=False)

    print("\n========== SLIPPAGE SCENARIOS ==========")
    print(result.to_string(index=False))

    # Ve bieu do
    plt.figure(figsize=(8, 5))

    plt.plot(
        result["one_way_slippage_pct"],
        result["estimated_slippage_cost"],
        marker="o",
        linewidth=2
    )

    plt.xlabel("One-way slippage (%)")
    plt.ylabel("Estimated slippage cost (USD)")
    plt.title("Estimated Slippage Cost by Scenario")
    plt.xticks([0, 0.05, 0.10])
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(CHART_FILE, dpi=150)
    plt.close()

    print("\n========== FILES CREATED ==========")
    print("Chi tiet:", DETAIL_FILE)
    print("Tong hop:", SUMMARY_FILE)
    print("Bieu do:", CHART_FILE)

    print(
        "\nLUU Y: Day la mo phong chi phi tren cac tin hieu "
        "BUY/SELL, khong phai chi phi giao dich thuc te."
    )
    print(
        "Tin hieu SELL chua duoc xac nhan co vi the de ban; "
        "ORDER_QTY la so luong gia dinh."
    )


if __name__ == "__main__":
    main()
