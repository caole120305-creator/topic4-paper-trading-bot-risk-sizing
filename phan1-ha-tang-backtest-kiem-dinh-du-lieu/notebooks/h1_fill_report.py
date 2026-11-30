"""Chạy từ thư mục gốc dự án:  python notebooks/h1_fill_report.py
Sinh ra 5 tệp trong notebooks/:
  h1_ma_pct.csv        (mục 5.2: số phiên MA bị lệch và tỷ lệ %, mẫu số = len)
  h1_state_flips.csv   (mục 5.2: số phiên đảo trạng thái MA20/50)
  h1_raw_vs_all.csv    (mục 5.4: raw so với all, Train/Test/Full)
  h1_fee.csv           (mục 6: độ nhạy với phí 0,1%)
  hinh1_nvda.png       (Hình 1: NVDA quanh hai lần tách 2021 và 2024)
"""
import sys
sys.path.append("src")
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from backtest_engine import BacktestEngine, ma_cross_signals

SYMBOLS = ["AAPL", "TSLA", "NVDA", "GOOGL", "MSFT"]
START, END = "2020-01-01", "2026-11-15"
PERIODS = {"Train": ("2020-01-01", "2022-12-31"),
           "Test": ("2023-01-01", "2026-11-15"),
           "Full": ("2020-01-01", "2026-11-15")}
PAIRS = [(20, 50), (50, 200)]
SPLITS = {"AAPL": ["2020-08-31"], "TSLA": ["2020-08-31", "2022-08-25"],
          "NVDA": ["2021-07-20", "2024-06-10"], "GOOGL": ["2022-07-18"], "MSFT": []}
OUT = "notebooks/"


def load(sym, adj):
    return pd.read_parquet(f"data/{sym}_{adj}.parquet")


# ---------- A. Mục 5.2: tỷ lệ phiên MA bị lệch, mẫu số = len(2020-01-01..2026-11-15) ----------
rows = []
for sym in SYMBOLS:
    idx = load(sym, "raw").index
    n_range = len(load(sym, "raw").loc[START:END])          # mẫu số
    for w in (20, 50, 100, 200):
        flagged = pd.Series(False, index=idx)
        for d in SPLITS[sym]:
            pos = idx.get_indexer([pd.Timestamp(d, tz="UTC")], method="bfill")[0]
            flagged.iloc[pos: pos + w - 1] = True
        n_bad = int(flagged.loc[START:END].sum())           # tử số, chỉ đếm trong khoảng START..END
        rows.append({"Symbol": sym, "Window": w, "SoPhienLech": n_bad,
                     "MauSo_len": n_range, "Pct": round(n_bad / n_range * 100, 2)})
ma = pd.DataFrame(rows)
tot = ma.groupby("Window").agg(SoPhienLech=("SoPhienLech", "sum"), MauSo_len=("MauSo_len", "sum")).reset_index()
tot["Symbol"] = "GOP_5_MA"
tot["Pct"] = (tot["SoPhienLech"] / tot["MauSo_len"] * 100).round(2)
ma = pd.concat([ma, tot[ma.columns]], ignore_index=True)
ma.to_csv(OUT + "h1_ma_pct.csv", index=False)
print("=== 5.2: số phiên MA bị lệch ===")
print(ma.to_string(index=False))

# số phiên đảo trạng thái "MA20 > MA50" giữa raw và split, cùng mẫu số len(START..END)
rows = []
for sym in SYMBOLS:
    r, sp = load(sym, "raw")["close"], load(sym, "split")["close"]
    st_r = r.rolling(20).mean() > r.rolling(50).mean()
    st_s = sp.rolling(20).mean() > sp.rolling(50).mean()
    valid = r.rolling(50).mean().notna()
    diff = (st_r != st_s)[valid]
    rows.append({"Symbol": sym, "PhienDaoTrangThai": int(diff.loc[START:END].sum()),
                 "MauSo_len": int(valid.loc[START:END].sum())})
flips = pd.DataFrame(rows)
flips.to_csv(OUT + "h1_state_flips.csv", index=False)
print("\n=== 5.2: đảo trạng thái MA20/50 (raw so với split) ===")
print(flips.to_string(index=False))

# ---------- B. Mục 5.4: raw so với all ----------
# tín hiệu tính từ giá raw, khớp lệnh và tính tài sản trên giá all => chênh lệch chỉ do tín hiệu
rows = []
for sym in SYMBOLS:
    raw, allx = load(sym, "raw"), load(sym, "all")
    for s, l in PAIRS:
        sr = ma_cross_signals(raw["close"], s, l)
        sa = ma_cross_signals(allx["close"], s, l)
        for pname, (st, en) in PERIODS.items():
            a, b = sr.loc[st:en], sa.loc[st:en]
            r_bad = BacktestEngine(allx, sr, start=st, end=en).run()
            r_ok = BacktestEngine(allx, sa, start=st, end=en).run()
            rows.append({
                "Symbol": sym, "MA": f"{s}/{l}", "Period": pname,
                "TinHieuGia": int(((a != 0) & (b == 0)).sum()),
                "BoLo": int(((a == 0) & (b != 0)).sum()),
                "NguocChieu": int(((a != 0) & (b != 0) & (a != b)).sum()),
                "Lenh_raw": r_bad["Closed Trades"], "Lenh_all": r_ok["Closed Trades"],
                "Ret_raw(%)": r_bad["Total Return (%)"], "Ret_all(%)": r_ok["Total Return (%)"],
                "Delta(%)": round(r_bad["Total Return (%)"] - r_ok["Total Return (%)"], 2)})
rva = pd.DataFrame(rows)
rva.to_csv(OUT + "h1_raw_vs_all.csv", index=False)
pd.set_option("display.width", 250)
print("\n=== 5.4: raw so với all ===")
print(rva.to_string(index=False))

# ---------- C. Mục 6: độ nhạy với phí 0,1% mỗi chiều (MA20/50, giá all) ----------
rows = []
for sym in SYMBOLS:
    allx = load(sym, "all")
    sa = ma_cross_signals(allx["close"], 20, 50)
    for pname in ("Train", "Test"):
        st, en = PERIODS[pname]
        r0 = BacktestEngine(allx, sa, start=st, end=en, fee=0.0).run()
        r1 = BacktestEngine(allx, sa, start=st, end=en, fee=0.001).run()
        rows.append({"Symbol": sym, "Period": pname,
                     "Ret_fee0(%)": r0["Total Return (%)"], "Ret_fee0.1%(%)": r1["Total Return (%)"],
                     "Delta(%)": round(r1["Total Return (%)"] - r0["Total Return (%)"], 2),
                     "Sharpe_fee0": r0["Sharpe Ratio"], "Sharpe_fee0.1%": r1["Sharpe Ratio"],
                     "ClosedTrades": r1["Closed Trades"]})
fee = pd.DataFrame(rows)
fee.to_csv(OUT + "h1_fee.csv", index=False)
print("\n=== 6: độ nhạy với phí ===")
print(fee.to_string(index=False))

# ---------- D. Hình 1: NVDA quanh hai lần tách, kèm marker tín hiệu ----------
raw, spl = load("NVDA", "raw")["close"], load("NVDA", "split")["close"]
sig_r, sig_s = ma_cross_signals(raw, 20, 50), ma_cross_signals(spl, 20, 50)
events = [("20/07/2021", "2021-07-20", "4:1"), ("10/06/2024", "2024-06-10", "10:1")]
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for r, (label, d0s, ratio) in enumerate(events):
    d0 = pd.Timestamp(d0s, tz="UTC")
    sl = slice(d0 - pd.Timedelta(days=120), d0 + pd.Timedelta(days=120))
    for c, (s, sg, name) in enumerate([(raw, sig_r, "Giá raw"),
                                       (spl, sig_s, "Giá điều chỉnh split (đã điều chỉnh cả split 4:1 và 10:1)")]):
        ax = axes[r][c]
        px = s.loc[sl]
        ax.plot(px.index, px.values, alpha=.4, label="Giá đóng cửa")
        ax.plot(s.rolling(20).mean().loc[sl], label="MA20")
        ax.plot(s.rolling(50).mean().loc[sl], label="MA50")
        ax.axvline(d0, ls="--", c="gray")
        g = sg.loc[sl]
        for dt, v in g[g != 0].items():
            other = sig_s.loc[dt] if c == 0 else sig_r.loc[dt]
            fake = (other != v)          # tín hiệu không trùng với chuỗi còn lại
            color = "red" if (c == 0 and fake) else "black"
            ax.scatter(dt, s.loc[dt], marker="^" if v > 0 else "v", s=70, c=color, zorder=5)
        ax.set_ylabel("Giá (USD)")
        ax.set_title(f"NVDA, tách {ratio} ngày {label}: {name}", fontsize=10)
        ax.legend(fontsize=8)
fig.suptitle("▲ mua, ▼ bán (từ ma_cross_signals); đỏ = tín hiệu giả trên raw (không có trên split)", fontsize=11)
plt.tight_layout()
plt.savefig(OUT + "hinh1_nvda.png", dpi=200)
print("\nĐã lưu: h1_ma_pct.csv, h1_state_flips.csv, h1_raw_vs_all.csv, h1_fee.csv, hinh1_nvda.png")