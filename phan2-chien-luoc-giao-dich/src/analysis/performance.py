import numpy as np
import pandas as pd


def calculate_performance(data, initial_capital=10000):

    data = data.copy()

    equity = data["Equity"]

    # Them von ban dau vao chuoi equity
    equity_with_initial = pd.concat([
        pd.Series([initial_capital]),
        equity.reset_index(drop=True)
    ], ignore_index=True)

    # 1. Total Return
    total_return = (
        equity.iloc[-1] / initial_capital - 1
    ) * 100

    # 2. CAGR
    start_date = data["Date"].iloc[0]
    end_date = data["Date"].iloc[-1]

    years = (end_date - start_date).days / 365.25

    if years > 0:
        cagr = (
            (equity.iloc[-1] / initial_capital)
            ** (1 / years) - 1
        ) * 100
    else:
        cagr = 0

    # 3. Annualized Volatility
    daily_returns = data["Daily_Return"].dropna()

    volatility = (
        daily_returns.std() * np.sqrt(252) * 100
    )

    # 4. Sharpe Ratio (risk-free rate = 0)
    if daily_returns.std() > 0:
        sharpe_ratio = (
            daily_returns.mean()
            / daily_returns.std()
        ) * np.sqrt(252)
    else:
        sharpe_ratio = 0

    # 5. Maximum Drawdown
    running_max = equity_with_initial.cummax()

    drawdown = (
        equity_with_initial / running_max - 1
    )

    max_drawdown = drawdown.min() * 100

    # 6. Return / Max Drawdown
    if max_drawdown < 0:
        return_over_mdd = total_return / abs(max_drawdown)
    else:
        return_over_mdd = np.nan

    # 7. Avg Capital Utilization (% von dang dau tu trung binh)
    if "Invested" in data.columns:
        utilization = (
            (data["Invested"] / data["Equity"]).mean() * 100
        )
    else:
        utilization = np.nan

    return {
        "Total Return (%)": total_return,
        "CAGR (%)": cagr,
        "Volatility (%)": volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Maximum Drawdown (%)": max_drawdown,
        "Return / MaxDD": return_over_mdd,
        "Avg Capital Utilization (%)": utilization
    }