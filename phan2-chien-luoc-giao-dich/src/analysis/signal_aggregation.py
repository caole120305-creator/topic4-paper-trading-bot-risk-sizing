
import sys
from pathlib import Path
import pandas as pd

# ==========================================
# 1. KHAI BAO DUONG DAN
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from src.indicators.ma import calculate_ma
from src.indicators.rsi import calculate_cutler_rsi
from src.strategies.ma_strategy import generate_ma_signals
from src.strategies.rsi_strategy import generate_rsi_signals


# ==========================================
# 2. DOC DU LIEU
# ==========================================

print("DANG DOC DU LIEU...")

data = pd.read_csv(BASE_DIR / "data" / "raw" / "AAPL.csv")

print("So dong du lieu ban dau:", len(data))


# ==========================================
# 3. TINH CAC CHI BAO
# ==========================================

data = calculate_ma(data)

data["RSI_Cutler"] = calculate_cutler_rsi(
    data,
    period=14
)


# ==========================================
# 4. TAO TIN HIEU MA VA RSI
# ==========================================

data = generate_ma_signals(data)

data = generate_rsi_signals(
    data,
    rsi_column="RSI_Cutler"
)


# ==========================================
# 5. LOAI BO CAC DONG CHUA DU CHI BAO
# ==========================================

valid = (
    data["MA20"].notna()
    & data["MA50"].notna()
    & data["RSI_Cutler"].notna()
)

data = data.loc[valid].copy()

print("So dong du lieu hop le:", len(data))


# ==========================================
# 6. CO CHE OR
# ==========================================

# Mot trong hai chi bao phat tin hieu.
# Neu hai chi bao phat tin hieu trai nguoc nhau,
# he thong khong giao dich.

def generate_or_signal(row):

    ma = row["MA_Signal"]
    rsi = row["RSI_Signal"]

    if ma == rsi and ma in ["BUY", "SELL"]:
        return ma

    if ma in ["BUY", "SELL"] and rsi == "HOLD":
        return ma

    if rsi in ["BUY", "SELL"] and ma == "HOLD":
        return rsi

    return "HOLD"


data["OR_Signal"] = data.apply(
    generate_or_signal,
    axis=1
)


# ==========================================
# 7. CO CHE AND TRONG CUA SO 5 PHIEN
# ==========================================

# MA phat BUY va RSI co BUY trong 5 phien truoc
# hoac ngay hien tai -> BUY.
#
# MA phat SELL va RSI co SELL trong 5 phien truoc
# hoac ngay hien tai -> SELL.

rsi_buy_recent = (
    data["RSI_Signal"]
    .eq("BUY")
    .rolling(window=6, min_periods=1)
    .max()
    .astype(bool)
)

rsi_sell_recent = (
    data["RSI_Signal"]
    .eq("SELL")
    .rolling(window=6, min_periods=1)
    .max()
    .astype(bool)
)

data["AND_Signal"] = "HOLD"

data.loc[
    (data["MA_Signal"] == "BUY") & rsi_buy_recent,
    "AND_Signal"
] = "BUY"

data.loc[
    (data["MA_Signal"] == "SELL") & rsi_sell_recent,
    "AND_Signal"
] = "SELL"

# ==========================================
# 8. CO CHE AND-STATE
# ==========================================

# MA20 > MA50 va RSI < 30 -> BUY
# MA20 < MA50 va RSI > 70 -> SELL

data["AND_State_Signal"] = "HOLD"

data.loc[
    (data["MA20"] > data["MA50"])
    & (data["RSI_Cutler"] < 30),
    "AND_State_Signal"
] = "BUY"

data.loc[
    (data["MA20"] < data["MA50"])
    & (data["RSI_Cutler"] > 70),
    "AND_State_Signal"
] = "SELL"


# ==========================================
# 8. THONG KE TIN HIEU
# ==========================================

print("\n===== KIEM DINH CO CHE GOM TIN HIEU =====")

strategies = [
    "MA_Signal",
    "RSI_Signal",
    "OR_Signal",
    "AND_Signal",
    "AND_State_Signal"
]

for column in strategies:

    print(f"\n{column}:")

    print(
        data[column].value_counts()
        .reindex(["BUY", "SELL", "HOLD"], fill_value=0)
    )


# ==========================================
# 9. SO SANH TONG SO TIN HIEU
# ==========================================

print("\n===== TONG SO TIN HIEU GIAO DICH =====")

for column in strategies:

    total = data[column].isin(
        ["BUY", "SELL"]
    ).sum()

    print(f"{column}: {total}")


# ==========================================
# 10. HIEN THI CAC PHIEN CO TIN HIEU
# ==========================================

print("\n===== CAC PHIEN CO TIN HIEU OR / AND =====")

signals = data[
    (data["OR_Signal"] != "HOLD")
    | (data["AND_Signal"] != "HOLD")
]

if len(signals) > 0:

    print(
        signals[
            [
                "Date",
                "Close",
                "MA_Signal",
                "RSI_Signal",
                "OR_Signal",
                "AND_Signal"
            ]
        ].head(20).to_string(index=False)
    )

else:

    print("Khong co phien nao phat tin hieu OR hoac AND.")


# ==========================================
# 11. KIEM TRA SO DONG DU LIEU
# ==========================================

print("\n===== KIEM TRA DU LIEU =====")

print("Tong so phien:", len(data))

print("So phien co tin hieu OR:", len(
    data[data["OR_Signal"] != "HOLD"]
))

print("So phien co tin hieu AND:", len(
    data[data["AND_Signal"] != "HOLD"]
))

print("\nHOAN THANH KIEM DINH GOM TIN HIEU!")
