
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. DUONG DAN
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "results"
    / "five_strategy_test_equity.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "results"
    / "five_strategy_test_equity.png"
)

# ==========================================
# 2. DOC DU LIEU
# ==========================================

print("DANG DOC DU LIEU EQUITY CURVE...")

data = pd.read_csv(INPUT_FILE)

data["Date"] = pd.to_datetime(data["Date"])

data = data.sort_values("Date")

print("SO DONG:", len(data))
print("CAC COT:", list(data.columns))

# ==========================================
# 3. VE EQUITY CURVE
# ==========================================

plt.figure(figsize=(14, 7))

strategies = [
    "MA_ONLY",
    "RSI_ONLY",
    "MA_RSI_OR",
    "MA_RSI_AND_STATE",
    "BUY_AND_HOLD"
]

for strategy in strategies:

    if strategy not in data.columns:
        print("THIEU COT:", strategy)
        continue

    plt.plot(
        data["Date"],
        data[strategy],
        label=strategy,
        linewidth=1.8
    )

plt.title(
    "Equity Curve Comparison - Test Period (2023-2026)"
)

plt.xlabel("Date")
plt.ylabel("Portfolio Value (USD)")

plt.legend()

plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nDA LUU BIEU DO:")
print(OUTPUT_FILE)
