import numpy as np
import pandas as pd

TRADING_DAYS = 252

def compute_metrics(equity: pd.Series, exposure: pd.Series,
                    trades: list, initial_cash: float) -> dict:
    """equity: giá trị tài khoản cuối mỗi phiên; exposure: tỷ trọng cổ phiếu/equity."""
    eq = pd.concat([pd.Series([initial_cash]), equity.reset_index(drop=True)],
                   ignore_index=True)
    rets = eq.pct_change().dropna()
    years = len(equity) / TRADING_DAYS
    total = eq.iloc[-1] / initial_cash - 1
    ann = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else np.nan
    sd = rets.std()
    sharpe = rets.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else np.nan  # rf = 0
    mdd = (eq / eq.cummax() - 1).min()
    n = len(trades)
    wins = sum(t["pnl"] > 0 for t in trades)
    return {
        "Total Return (%)": round(total * 100, 2),
        "Annualized Return (%)": round(ann * 100, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Max Drawdown (%)": round(mdd * 100, 2),
        "Return / Max Drawdown": round(total / abs(mdd), 2) if mdd < 0 else np.nan,
        "Avg Capital Utilization (%)": round(exposure.mean() * 100, 2),
        "Closed Trades": n,
        "Win Rate (%)": round(wins / n * 100, 2) if n else np.nan,
    }