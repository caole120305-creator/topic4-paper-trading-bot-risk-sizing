import os
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from portfolio_manager import PortfolioManager, TradingConfig, run_account_demo

REENTRY_WINDOW = 3   # [SUA-5] "vao lai nhanh" = mua lai trong <= 3 phien sau khi bi cat lo


# ============================ CAC HAM LOI ============================
def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range tu High, Low, Close."""
    high, low = df["high"], df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def paper_position_sizer(
    buying_power: float,
    price: float,
    risk_per_trade: float = 0.02,
    max_position_size: float = 1000.0,
) -> Tuple[int, bool]:
    """Ham dinh co cua bai bao tr.6 (+ guard khong vuot suc mua). Tra ve (qty, is_capped)."""
    if price <= 0 or buying_power < price:
        return 0, False
    raw_budget = buying_power * risk_per_trade
    is_capped = raw_budget > max_position_size
    risk_amount = min(raw_budget, max_position_size)
    qty = max(1, int(risk_amount / price))
    if qty * price > buying_power:
        qty = int(buying_power / price)
    return qty, is_capped


def volatility_risk_position_sizer(
    equity: float,
    buying_power: float,
    entry_price: float,
    atr_value: float,
    risk_per_trade: float = 0.01,
    atr_multiplier: float = 2.0,
    max_position_pct: float = 0.25,
    fixed_stop_pct: Optional[float] = None,   # [SUA-3] None = Stop theo ATR; 0.05 = Stop co dinh 5%
) -> Tuple[int, float, bool]:
    """Dinh co theo rui ro that:
       Qty = min( floor(Equity*r / (Entry-Stop)), floor(min(BuyingPower, 25%*Equity) / Entry) ).
       Tra ve (qty, stop_price, is_capped)."""
    if entry_price <= 0 or buying_power < entry_price:
        return 0, 0.0, False

    if fixed_stop_pct is not None:                                   # [SUA-3]
        stop_distance = fixed_stop_pct * entry_price
    elif pd.notna(atr_value) and atr_value > 0:
        stop_distance = atr_multiplier * atr_value
    else:
        stop_distance = 0.05 * entry_price
    stop_distance = max(stop_distance, 0.01 * entry_price)           # san 1% gia vao
    stop_price = entry_price - stop_distance

    risk_budget = equity * risk_per_trade
    qty_by_risk = int(risk_budget / stop_distance)

    max_pos_value = min(buying_power, max_position_pct * equity)
    qty_by_cap = int(max_pos_value / entry_price)

    is_capped = qty_by_risk > qty_by_cap
    final_qty = max(0, min(qty_by_risk, qty_by_cap))
    return final_qty, stop_price, is_capped


@dataclass
class RiskConfig:
    name: str
    sizing_mode: str                       # "paper" hoac "risk_atr"
    use_stop_loss: bool
    risk_per_trade: float                  # 0.01 hoac 0.02
    max_position_pct: float = 0.25
    atr_multiplier: float = 2.0
    fixed_stop_pct: Optional[float] = None  # [SUA-3]


# ============================ BO MO PHONG ============================
class PortfolioRiskSimulator:
    def __init__(self, initial_capital: float = 100000.0):
        self.initial_capital = initial_capital

    def prepare_indicators(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Tin hieu giu nguyen bai bao: MA20/50 cat nhau hoac RSI(14) < 30 / > 70 (RSI trung binh gian don)."""
        prepared = {}
        for sym, df in data_dict.items():
            d = df.copy()
            d["ma_short"] = d["close"].rolling(20).mean()
            d["ma_long"] = d["close"].rolling(50).mean()

            delta = d["close"].diff()
            gain = (delta.where(delta > 0, 0.0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
            rs = gain / loss.replace(0, np.nan)
            d["rsi"] = 100.0 - (100.0 / (1.0 + rs))
            d["atr"] = compute_atr(d, period=14)

            ma_buy = (d["ma_short"] > d["ma_long"]) & (d["ma_short"].shift(1) <= d["ma_long"].shift(1))
            ma_sell = (d["ma_short"] < d["ma_long"]) & (d["ma_short"].shift(1) >= d["ma_long"].shift(1))
            d["buy_signal"] = ma_buy | (d["rsi"] < 30.0)
            d["sell_signal"] = ma_sell | (d["rsi"] > 70.0)
            prepared[sym] = d
        return prepared

    def run_scenario(
        self,
        prepared_data: Dict[str, pd.DataFrame],
        cfg: RiskConfig,
        start_date: str = "2020-01-01",
        end_date: str = "2026-11-15",
    ) -> Dict:
        symbols = list(prepared_data.keys())
        common_dates = sorted(
            set.intersection(*(set(df.loc[start_date:end_date].index) for df in prepared_data.values()))
        )

        cash = self.initial_capital
        positions: Dict[str, Dict] = {}
        last_stop_idx: Dict[str, int] = {}      # [SUA-5] phien gan nhat bi cat lo cua tung ma
        equity_records, trade_records = [], []
        total_entries = capped_entries = 0

        def close_position(sym, exit_date, exit_price, reason):
            nonlocal cash
            pos = positions[sym]
            proceeds = pos["qty"] * exit_price
            pnl = proceeds - pos["qty"] * pos["entry_price"]
            cash += proceeds
            trade_records.append({
                "symbol": sym, "entry_date": pos["entry_date"], "exit_date": exit_date,
                "qty": pos["qty"], "entry_price": pos["entry_price"], "exit_price": exit_price,
                "stop_price": pos["stop_price"], "exit_reason": reason,
                "quick_reentry": pos["quick_reentry"],
                "pnl": pnl, "pnl_pct_equity": pnl / pos["entry_equity"] * 100.0,
            })
            del positions[sym]

        for idx in range(len(common_dates)):                         # [SUA-1]
            curr_date = common_dates[idx]
            next_date = common_dates[idx + 1] if idx + 1 < len(common_dates) else None

            # 1. Stop-Loss noi phien: neu Low <= stop thi khop tai min(Open, stop)
            if cfg.use_stop_loss:
                for sym in list(positions.keys()):
                    bar = prepared_data[sym].loc[curr_date]
                    if bar["low"] <= positions[sym]["stop_price"]:
                        exit_price = float(min(bar["open"], positions[sym]["stop_price"]))
                        close_position(sym, curr_date, exit_price, "STOP_LOSS")
                        last_stop_idx[sym] = idx

            # 2. Ghi nhan NAV va ty le dung von cuoi phien
            invested_val = sum(
                positions[s]["qty"] * float(prepared_data[s].loc[curr_date, "close"]) for s in positions
            )
            total_equity = cash + invested_val
            cap_util = (invested_val / total_equity) * 100.0 if total_equity > 0 else 0.0
            equity_records.append({"date": curr_date, "equity": total_equity, "cap_util": cap_util})

            if next_date is None:                                    # [SUA-1] phien cuoi: chi dinh gia
                break

            # 3. Tin hieu hinh thanh o dong cua t -> khop tai Open phien t+1
            for sym in symbols:
                row_curr = prepared_data[sym].loc[curr_date]
                next_open = float(prepared_data[sym].loc[next_date, "open"])
                atr_val = float(row_curr["atr"]) if pd.notna(row_curr["atr"]) else 0.025 * next_open

                if row_curr["sell_signal"] and sym in positions:
                    close_position(sym, next_date, next_open, "SIGNAL_SELL")

                elif row_curr["buy_signal"] and sym not in positions:
                    if cfg.sizing_mode == "paper":
                        qty, is_capped = paper_position_sizer(cash, next_open, cfg.risk_per_trade, 1000.0)
                        stop_dist = max(cfg.atr_multiplier * atr_val, 0.01 * next_open)
                        stop_price = next_open - stop_dist
                    else:
                        qty, stop_price, is_capped = volatility_risk_position_sizer(
                            total_equity, cash, next_open, atr_val,
                            cfg.risk_per_trade, cfg.atr_multiplier, cfg.max_position_pct,
                            fixed_stop_pct=cfg.fixed_stop_pct,
                        )

                    cost = qty * next_open
                    if qty > 0 and cost <= cash:
                        cash -= cost
                        total_entries += 1
                        capped_entries += int(is_capped)
                        positions[sym] = {
                            "qty": qty, "entry_price": next_open, "stop_price": stop_price,
                            "entry_equity": total_equity, "entry_date": next_date,
                            "quick_reentry": (sym in last_stop_idx and idx - last_stop_idx[sym] <= REENTRY_WINDOW),
                        }

        eq_df = pd.DataFrame(equity_records).set_index("date")
        trades_df = pd.DataFrame(trade_records)
        metrics = self._summarize_metrics(cfg.name, eq_df, trades_df, total_entries, capped_entries)
        return {"metrics": metrics, "equity_df": eq_df, "trades_df": trades_df}

    def _summarize_metrics(self, name, eq_df, trades_df, total_entries, capped_entries) -> Dict:
        rets = eq_df["equity"].pct_change().dropna()
        total_ret = (eq_df["equity"].iloc[-1] / self.initial_capital - 1.0) * 100.0
        cum_max = eq_df["equity"].cummax()
        max_dd = abs(((eq_df["equity"] - cum_max) / cum_max * 100.0).min())
        ret_over_dd = total_ret / max_dd if max_dd > 0 else 0.0
        sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0
        capped_pct = (capped_entries / total_entries * 100.0) if total_entries > 0 else 0.0
        worst = trades_df["pnl_pct_equity"].min() if not trades_df.empty else 0.0
        return {
            "Kich ban": name,
            "Avg Cap Util (%)": round(eq_df["cap_util"].mean(), 2),
            "Capped Trades (%)": round(capped_pct, 1),
            "Total Return (%)": round(total_ret, 2),
            "Max Drawdown (%)": round(max_dd, 2),
            "Return / MaxDD": round(ret_over_dd, 2),
            "Sharpe Ratio": round(sharpe, 2),
            "Worst Trade (% Equity)": round(worst, 2),
            "Closed Trades": len(trades_df),
        }


# ============================ CHAN DOAN / VE HINH ============================
def diagnose(res: Dict, label: str) -> None:
    """[SUA-5] Kiem chung 2 gia thuyet trong bao cao:
       (a) lenh te nhat vuot -1% la do gap qua dem?  (b) bi quet stop roi vao lai ngay?"""
    t = res["trades_df"]
    print(f"\n--- CHAN DOAN {label} ---")
    if t.empty:
        print("(khong co lenh)")
        return
    bad = t[t["pnl_pct_equity"] < -1.0]
    print(f"So lenh lo < -1% von: {len(bad)} / {len(t)}")
    if not bad.empty:
        print("Theo ly do thoat:\n", bad.groupby("exit_reason").size().to_string())
        sl = bad[bad["exit_reason"] == "STOP_LOSS"].copy()
        if not sl.empty:
            sl["gap_xuong_duoi_stop"] = sl["exit_price"] < sl["stop_price"] - 1e-9
            print(f"Trong do STOP_LOSS khop duoi muc stop (gap): {int(sl['gap_xuong_duoi_stop'].sum())} / {len(sl)}")
        cols = ["symbol", "entry_date", "exit_date", "entry_price", "stop_price",
                "exit_price", "exit_reason", "pnl_pct_equity"]
        print("10 lenh te nhat:\n", t.sort_values("pnl_pct_equity").head(10)[cols].to_string(index=False))
    n_stop = int((t["exit_reason"] == "STOP_LOSS").sum())
    n_re = int(t["quick_reentry"].sum())
    print(f"So lan bi cat lo: {n_stop}; so lenh vao lai trong <= {REENTRY_WINDOW} phien sau cat lo: {n_re}")


def plot_role3_charts(results: Dict[str, Dict]) -> None:
    plt.figure(figsize=(10, 5))
    for key, res in results.items():
        if key == "F":                      # F la kich ban doi chung, khong thuoc ma tran 2x2
            continue
        eq = res["equity_df"]["equity"]
        dd = (eq - eq.cummax()) / eq.cummax() * 100.0
        plt.plot(dd.index, dd.values, label=res["metrics"]["Kich ban"], linewidth=1.3)
    plt.title("So sanh Underwater Drawdown (%) giua cac kich ban Ma tran 2x2")
    plt.ylabel("Drawdown (%)")
    plt.xlabel("Thoi gian")
    plt.legend(loc="lower left", fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("slide8_drawdown.png", dpi=200)
    plt.close()

    plt.figure(figsize=(9, 4.5))
    for key in ["C", "D"]:
        if key in results and not results[key]["trades_df"].empty:
            plt.hist(results[key]["trades_df"]["pnl_pct_equity"], bins=30, alpha=0.55,
                     label=results[key]["metrics"]["Kich ban"])
    plt.axvline(-1.0, color="red", linestyle="--", label="Nguong rui ro muc tieu (-1% Equity)")
    plt.title("Phan phoi PnL tren tung lenh (% Equity): Khong Stop-Loss (C) vs Co Stop-Loss (D)")
    plt.xlabel("Lai / Lo moi lenh (% tren Tong tai san)")
    plt.ylabel("So luong lenh")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("slide9_trade_pnl.png", dpi=200)
    plt.close()


# ============================ DU LIEU ============================
def load_alpaca_daily(api, symbol: str, start: str, end: str, min_rows: int = 300) -> pd.DataFrame:
    """[SUA-2] get_bars (bai bao tr.4) co xu ly loi. KHAC bai bao: adjustment='all' (bai: 'raw');
    khoang ngay co dinh (bai: days=100)."""
    from alpaca_trade_api.rest import TimeFrame
    try:
        df = api.get_bars(symbol, TimeFrame.Day, start=start, end=end, adjustment="all").df
    except Exception as exc:
        raise SystemExit(f"[LOI] Khong lay duoc du lieu {symbol} tu Alpaca: {exc}")
    if df is None or df.empty:
        raise SystemExit(f"[LOI] Alpaca tra ve du lieu RONG cho {symbol} ({start} -> {end}).")
    need = ["open", "high", "low", "close", "volume"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"[LOI] Du lieu {symbol} thieu cot: {missing}")
    if df.index.tz is not None:
        df.index = df.index.tz_convert("America/New_York")
    df.index = pd.to_datetime(df.index.date)
    df = df[need].dropna()
    if len(df) < min_rows:
        raise SystemExit(f"[LOI] {symbol} chi co {len(df)} phien (< {min_rows}); kiem tra khoang ngay / feed.")
    return df


def make_synthetic_data(symbols, seed: int = 42) -> Dict[str, pd.DataFrame]:
    """[SUA-6] Du lieu GIA (random walk) chi de kiem tra code chay duoc. KET QUA VO NGHIA."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", "2026-11-15")
    out = {}
    for s in symbols:
        n = len(idx)
        close = 100 * np.exp(np.cumsum(rng.normal(0.0006, 0.02, n)))
        open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, 0.004, n))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
        out[s] = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                               "volume": 1e6}, index=idx)
    return out


# ============================ CHAY THI NGHIEM ============================
def build_configs() -> Dict[str, RiskConfig]:
    return {
        "A": RiskConfig("A. Goc bai bao ($1k cap) + Khong Stop", "paper", False, 0.02),
        "B": RiskConfig("B. Goc bai bao ($1k cap) + Co Stop (2*ATR)", "paper", True, 0.02),
        "C": RiskConfig("C. Dinh co ATR (risk 1%, tran 25%) + Khong Stop", "risk_atr", False, 0.01),
        "D": RiskConfig("D. Dinh co ATR (risk 1%, tran 25%) + Co Stop (2*ATR)", "risk_atr", True, 0.01),
        "E": RiskConfig("E. Do nhay: Dinh co ATR (risk 2%, tran 25%) + Co Stop", "risk_atr", True, 0.02),
        # [SUA-3] doi chung: Stop co dinh 5% => vi the co so = 1%/5% = 20% von
        "F": RiskConfig("F. Doi chung: Stop co dinh 5% (risk 1%, tran 25%) + Co Stop",
                        "risk_atr", True, 0.01, fixed_stop_pct=0.05),
    }


def check_max1(raw_data: Dict[str, pd.DataFrame]) -> None:
    """[SUA-4] max(1, ...) cua ham goc chi kich hoat khi int(1000/gia) = 0, tuc gia mo cua > 1000.
       qty >= 2 <=> gia mo cua <= 500 (KHONG phai dieu kien kich hoat max(1,...))."""
    print("\nKiem tra max(1, ...) cua ham goc tr.6 (gia mo cua cao nhat tu 2020):")
    for s, d in raw_data.items():
        pmax = float(d.loc["2020-01-01":, "open"].max())
        if pmax <= 500:
            note = "qty luon >= 2; max(1,...) khong kich hoat"
        elif pmax <= 1000:
            note = "qty co luc = 1 nhung max(1,...) VAN CHUA kich hoat (chi kich hoat khi gia > 1000)"
        else:
            note = "max(1, ...) CO kich hoat"
        print(f"  {s}: {pmax:.2f} -> {note}")


def run_experiments(raw_data: Dict[str, pd.DataFrame]) -> None:
    check_max1(raw_data)
    sim = PortfolioRiskSimulator(initial_capital=100000.0)
    prep_data = sim.prepare_indicators(raw_data)
    configs = build_configs()

    all_tables = []
    for period_name, (s_date, e_date) in [
        ("TAP TRAIN (2020-2022)", ("2020-01-01", "2022-12-31")),
        ("TAP TEST (2023-2026)", ("2023-01-01", "2026-11-15")),
    ]:
        print(f"\n==================== {period_name} ====================")
        period_results, rows = {}, []
        for k, cfg in configs.items():
            res = sim.run_scenario(prep_data, cfg, start_date=s_date, end_date=e_date)
            period_results[k] = res
            row = {"Giai doan": period_name, **res["metrics"]}
            rows.append(row)
            all_tables.append(row)
            tag = "TEST" if "TEST" in period_name else "TRAIN"
            if not res["trades_df"].empty:
                res["trades_df"].to_csv(f"trades_{k}_{tag}.csv", index=False, encoding="utf-8-sig")
        print(pd.DataFrame(rows).drop(columns=["Giai doan"]).to_string(index=False))
        diagnose(period_results["D"], f"kich ban D - {period_name}")
        if "TEST" in period_name:
            plot_role3_charts(period_results)

    pd.DataFrame(all_tables).to_csv("bang_ket_qua_nguoi_3.csv", index=False, encoding="utf-8-sig")
    print("\n-> Da luu 'bang_ket_qua_nguoi_3.csv' va 'trades_<kich ban>_<TRAIN|TEST>.csv'")
    print("-> Da xuat 'slide8_drawdown.png' va 'slide9_trade_pnl.png'")


# ============================ TEST LOGIC ============================
def run_self_test() -> None:
    """[SUA-6] Kiem tra khong can mang: (1) PortfolioManager == paper_position_sizer o dau vao binh thuong,
       (2) max(1,...), (3) cong thuc dinh co theo rui ro dung nhu ve du TSLA trong docx."""
    class _Obj: pass

    class FakeAPI:
        def __init__(self, bp): self.bp = bp
        def get_account(self):
            a = _Obj(); a.buying_power = str(self.bp); a.equity = str(self.bp); return a
        def list_positions(self):
            p = _Obj(); p.symbol = "AAPL"; p.qty = "3"; return [p]

    # (1) hai ham cho cung ket qua
    for bp in (100000, 200000, 40000):
        pm = PortfolioManager(FakeAPI(bp), TradingConfig("k", "s"))
        for price in (10, 150, 400, 480, 600, 999):
            a = pm.calculate_position_size(price)
            b = paper_position_sizer(bp, price, 0.02, 1000.0)[0]
            assert a == b, f"Lech: bp={bp}, price={price}: PM={a}, sim={b}"
    print("[OK] PortfolioManager.calculate_position_size == paper_position_sizer (bp 40k/100k/200k)")

    # (2) max(1, ...) chi kich hoat khi gia > risk_amount
    pm = PortfolioManager(FakeAPI(100000), TradingConfig("k", "s"))
    assert pm.calculate_position_size(400) == 2
    assert pm.calculate_position_size(600) == 1      # qty = 1 nhung do int(1000/600)=1, CHUA phai max(1,..)
    assert pm.calculate_position_size(1500) == 1     # day moi la max(1, 0) kich hoat
    print("[OK] max(1,...): gia 1500 -> int(1000/1500)=0 -> max(1,0)=1 (kich hoat), gia 600 -> 1 tu int()")

    # (3) vi du TSLA: Equity 100k, risk 1%, entry 400, ATR 16 (stop cach 32)
    qty, stop, capped = volatility_risk_position_sizer(100000, 100000, 400.0, 16.0)
    assert qty == 31 and abs(stop - 368.0) < 1e-9 and not capped, (qty, stop, capped)
    assert qty * (400 - stop) <= 100000 * 0.01
    print(f"[OK] Vi du TSLA: qty={qty}, stop={stop}, tri gia={qty*400:,.0f} (12.4% von), rui ro={qty*32:,.0f} (<= 1% von)")

    # tran 25%: ATR/gia = 1% -> stop cham san 1% => bi chan o 25% von
    qty, stop, capped = volatility_risk_position_sizer(100000, 100000, 100.0, 0.5)
    assert capped and qty * 100.0 <= 25000
    print(f"[OK] Tran 25% von: qty={qty} (<= 250 co), is_capped={capped}")

    # PortfolioManager doc vi the
    assert pm.get_positions() == {"AAPL": 3.0}
    # Chot an toan Paper
    try:
        TradingConfig("k", "s", base_url="https://api.alpaca.markets")
        raise AssertionError("Phai chan dia chi Live")
    except ValueError:
        print("[OK] TradingConfig chan dia chi Live")
    print("\nTat ca test dat.")


# ============================ MAIN ============================
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "backtest"
    symbols = ["AAPL", "GOOGL", "MSFT", "TSLA", "NVDA"]

    if mode == "demo":
        run_account_demo()
    elif mode == "test":
        run_self_test()
    elif mode == "offline":
        matplotlib.use("Agg")
        print("!!! DU LIEU GIA - chi de kiem tra code, KHONG dung de bao cao ket qua !!!")
        run_experiments(make_synthetic_data(symbols))
    else:
        import alpaca_trade_api as tradeapi
        api = tradeapi.REST(                                   # giong bai bao tr.3: key tu bien moi truong
            os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_API_SECRET"),
            base_url="https://paper-api.alpaca.markets",
        )
        print("Dang tai du lieu 5 ma tu Alpaca (2019-01-01 -> 2026-11-15)...")
        raw = {}
        for s in symbols:
            raw[s] = load_alpaca_daily(api, s, "2019-01-01", "2026-11-15")
            print(f"  {s}: {len(raw[s])} phien, tu {raw[s].index[0].date()} den {raw[s].index[-1].date()}")
        run_experiments(raw)