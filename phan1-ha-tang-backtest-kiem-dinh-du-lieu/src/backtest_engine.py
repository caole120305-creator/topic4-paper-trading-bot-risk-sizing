import pandas as pd
from metrics import compute_metrics

def ma_cross_signals(close: pd.Series, short: int, long: int) -> pd.Series:
    """+1 khi MA ngắn cắt lên MA dài, -1 khi cắt xuống, 0 còn lại (tính từ giá đóng cửa t)."""
    s, l = close.rolling(short).mean(), close.rolling(long).mean()
    above = s > l
    prev = above.shift(1, fill_value=False)
    valid = l.notna() & l.shift(1).notna()     # tránh tín hiệu giả ở giai đoạn warm-up
    sig = pd.Series(0, index=close.index)
    sig[(above & ~prev) & valid] = 1
    sig[(~above & prev) & valid] = -1
    return sig

class BacktestEngine:
    def __init__(self, data: pd.DataFrame, signals: pd.Series,
                 initial_cash=100_000.0, start=None, end=None, fee=0.0):
        self.df = data.loc[start:end]
        self.sig = signals.reindex(self.df.index).fillna(0)
        self.cash0, self.fee = initial_cash, fee

    def run(self) -> dict:
        cash, shares, cost, pending = self.cash0, 0, 0.0, 0
        eq, expo, trades = [], [], []
        for ts, row in self.df.iterrows():
            # 1) khớp lệnh chờ ở giá Open phiên hôm nay (tín hiệu của phiên hôm qua)
            if pending == 1 and shares == 0:
                qty = int(cash / (row["open"] * (1 + self.fee)))
                if qty > 0:
                    cost = qty * row["open"] * (1 + self.fee)
                    cash -= cost; shares = qty
            elif pending == -1 and shares > 0:
                proceeds = shares * row["open"] * (1 - self.fee)
                cash += proceeds
                trades.append({"exit": ts, "pnl": proceeds - cost})
                shares = 0
            # 2) ghi nhận cuối phiên
            equity = cash + shares * row["close"]
            eq.append(equity); expo.append(shares * row["close"] / equity)
            # 3) tín hiệu từ giá đóng cửa hôm nay -> khớp ở Open phiên sau
            pending = int(self.sig.loc[ts])
        idx = self.df.index
        res = compute_metrics(pd.Series(eq, idx), pd.Series(expo, idx),
                              trades, self.cash0)
        res["Signals"] = int((self.sig != 0).sum())
        return res

def buy_and_hold(data, initial_cash=100_000.0, start=None, end=None) -> dict:
    df = data.loc[start:end]
    qty = int(initial_cash / df["open"].iloc[0])
    cash = initial_cash - qty * df["open"].iloc[0]
    equity = cash + qty * df["close"]
    expo = qty * df["close"] / equity
    res = compute_metrics(equity, expo, [], initial_cash)
    res["Signals"] = 1
    return res