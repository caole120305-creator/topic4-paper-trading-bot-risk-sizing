import sys; sys.path.append("src")
import pandas as pd
from backtest_engine import BacktestEngine, ma_cross_signals

SYMBOLS = ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]
PERIODS = {"Train": ("2020-01-01", "2022-12-31"),
           "Test": ("2023-01-01", "2026-11-15"),
           "Full": ("2020-01-01", "2026-11-15")}
PAIRS = [(20, 50), (50, 200)]

rows = []
for sym in SYMBOLS:
    raw = pd.read_parquet(f"data/{sym}_raw.parquet")
    spl = pd.read_parquet(f"data/{sym}_split.parquet")
    for s, l in PAIRS:
        sig_raw = ma_cross_signals(raw["close"], s, l)   # tín hiệu từ giá raw
        sig_spl = ma_cross_signals(spl["close"], s, l)   # tín hiệu chuẩn
        for pname, (st, en) in PERIODS.items():
            a, b = sig_raw.loc[st:en], sig_spl.loc[st:en]
            # Cả hai chạy trên GIÁ split-adjusted => chênh lệch chỉ do tín hiệu
            r_bad = BacktestEngine(spl, sig_raw, start=st, end=en).run()
            r_ok = BacktestEngine(spl, sig_spl, start=st, end=en).run()
            rows.append({
                "Symbol": sym, "MA": f"{s}/{l}", "Period": pname,
                "TinHieuGia": int(((a != 0) & (b == 0)).sum()),    # raw có, chuẩn không
                "BoLo": int(((a == 0) & (b != 0)).sum()),          # chuẩn có, raw không
                "NguocChieu": int(((a != 0) & (b != 0) & (a != b)).sum()),
                "Lenh_raw": r_bad["Closed Trades"], "Lenh_chuan": r_ok["Closed Trades"],
                "Ret_raw(%)": r_bad["Total Return (%)"], "Ret_chuan(%)": r_ok["Total Return (%)"],
                "Delta(%)": round(r_bad["Total Return (%)"] - r_ok["Total Return (%)"], 2),
            })

out = pd.DataFrame(rows)
out.to_csv("notebooks/h1_slide3.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(out.to_string(index=False))