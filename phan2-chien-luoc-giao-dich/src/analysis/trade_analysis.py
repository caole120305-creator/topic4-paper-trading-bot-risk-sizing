
import pandas as pd

from .cost_analysis import CostAnalyzer, TradingCostConfig


def analyze_trades(
    data,
    signal_column,
    initial_capital=10000.0,
    cost_analyzer=None
):
    """
    Phan tich giao dich BUY va SELL.

    Quy tac:
    - Tin hieu phien truoc thuc hien tai Open phien hien tai.
    - Chi mua khi chua co vi the.
    - Chi ban khi dang co vi the.
    - Co the tinh Commission va Slippage.
    - Ghi nhan giao dich da dong va con mo.

    Neu khong truyen cost_analyzer:
    Mac dinh khong tinh Commission va Slippage.
    """

    data = data.copy().reset_index(drop=True)

    if data.empty:
        raise ValueError("Du lieu dau vao dang rong.")

    required_columns = [
        "Date",
        "Open",
        "Close",
        signal_column
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Thieu cot du lieu: {column}"
            )

    # Mac dinh khong co chi phi
    if cost_analyzer is None:
        cost_analyzer = CostAnalyzer(
            TradingCostConfig(
                commission_rate=0.0,
                slippage_rate=0.0
            )
        )

    cash = float(initial_capital)
    quantity = 0.0

    entry_price = None
    entry_date = None
    entry_value = None
    entry_commission = 0.0
    entry_slippage = 0.0

    trades = []

    total_commission = 0.0
    total_slippage = 0.0

    # ======================================
    # 1. DUYET TIN HIEU GIAO DICH
    # ======================================

    for i in range(1, len(data)):

        signal = data.loc[
            i - 1,
            signal_column
        ]

        market_price = float(
            data.loc[i, "Open"]
        )

        execution_date = data.loc[
            i,
            "Date"
        ]

        if market_price <= 0:
            continue

        # ==================================
        # BUY
        # ==================================

        if signal == "BUY" and quantity == 0 and cash > 0:

            execution_price = (
                cost_analyzer.calculate_execution_price(
                    market_price,
                    "BUY"
                )
            )

            commission_rate = (
                cost_analyzer.config.commission_rate
            )

            # Tinh so co phieu, bao gom ca commission
            quantity = cash / (
                execution_price
                * (1 + commission_rate)
            )

            trade_value = quantity * execution_price

            entry_commission = (
                cost_analyzer.calculate_commission(
                    quantity,
                    execution_price
                )
            )

            entry_slippage = (
                abs(execution_price - market_price)
                * quantity
            )

            # Tong tien da chi ra khi mua
            entry_value = (
                trade_value + entry_commission
            )

            cash -= entry_value

            entry_price = execution_price
            entry_date = execution_date

            total_commission += entry_commission
            total_slippage += entry_slippage

        # ==================================
        # SELL
        # ==================================

        elif signal == "SELL" and quantity > 0:

            execution_price = (
                cost_analyzer.calculate_execution_price(
                    market_price,
                    "SELL"
                )
            )

            gross_exit_value = (
                quantity * execution_price
            )

            exit_commission = (
                cost_analyzer.calculate_commission(
                    quantity,
                    execution_price
                )
            )

            exit_slippage = (
                abs(execution_price - market_price)
                * quantity
            )

            # Tien thu ve sau khi tru commission
            exit_value = (
                gross_exit_value - exit_commission
            )

            profit_loss = (
                exit_value - entry_value
            )

            return_pct = (
                profit_loss / entry_value
            ) * 100 if entry_value > 0 else 0.0

            total_trade_commission = (
                entry_commission + exit_commission
            )

            total_trade_slippage = (
                entry_slippage + exit_slippage
            )

            trades.append({
                "Status": "CLOSED",
                "Entry Date": entry_date,
                "Exit Date": execution_date,
                "Entry Price": entry_price,
                "Exit Price": execution_price,
                "Quantity": quantity,
                "Entry Value": entry_value,
                "Exit Value": exit_value,
                "Entry Commission": entry_commission,
                "Exit Commission": exit_commission,
                "Total Commission": total_trade_commission,
                "Total Slippage": total_trade_slippage,
                "Total Cost": (
                    total_trade_commission
                    + total_trade_slippage
                ),
                "Profit/Loss": profit_loss,
                "Unrealized PnL": 0.0,
                "Return (%)": return_pct,
                "Result": (
                    "WIN" if profit_loss > 0
                    else "LOSS" if profit_loss < 0
                    else "BREAKEVEN"
                )
            })

            cash += exit_value
            quantity = 0.0

            total_commission += exit_commission
            total_slippage += exit_slippage

            entry_price = None
            entry_date = None
            entry_value = None
            entry_commission = 0.0
            entry_slippage = 0.0

    # ======================================
    # 2. GHI NHAN VI THE CON MO CUOI KY
    # ======================================

    if quantity > 0:

        last_close = float(
            data.iloc[-1]["Close"]
        )

        market_value = quantity * last_close

        unrealized_pnl = (
            market_value - entry_value
        )

        return_pct = (
            unrealized_pnl / entry_value
        ) * 100 if entry_value > 0 else 0.0

        trades.append({
            "Status": "OPEN",
            "Entry Date": entry_date,
            "Exit Date": None,
            "Entry Price": entry_price,
            "Exit Price": None,
            "Quantity": quantity,
            "Entry Value": entry_value,
            "Exit Value": None,
            "Entry Commission": entry_commission,
            "Exit Commission": 0.0,
            "Total Commission": entry_commission,
            "Total Slippage": entry_slippage,
            "Total Cost": (
                entry_commission + entry_slippage
            ),
            "Profit/Loss": 0.0,
            "Unrealized PnL": unrealized_pnl,
            "Return (%)": return_pct,
            "Result": "OPEN"
        })

    # ======================================
    # 3. TAO TRADE LOG
    # ======================================

    columns = [
        "Status",
        "Entry Date",
        "Exit Date",
        "Entry Price",
        "Exit Price",
        "Quantity",
        "Entry Value",
        "Exit Value",
        "Entry Commission",
        "Exit Commission",
        "Total Commission",
        "Total Slippage",
        "Total Cost",
        "Profit/Loss",
        "Unrealized PnL",
        "Return (%)",
        "Result"
    ]

    trade_log = pd.DataFrame(
        trades,
        columns=columns
    )

    # ======================================
    # 4. TACH GIAO DICH DA DONG
    # ======================================

    closed_trades = trade_log[
        trade_log["Status"] == "CLOSED"
    ]

    open_trades = trade_log[
        trade_log["Status"] == "OPEN"
    ]

    winning_trades = closed_trades[
        closed_trades["Profit/Loss"] > 0
    ]

    losing_trades = closed_trades[
        closed_trades["Profit/Loss"] < 0
    ]

    gross_profit = winning_trades[
        "Profit/Loss"
    ].sum()

    gross_loss = abs(
        losing_trades["Profit/Loss"].sum()
    )

    # ======================================
    # 5. TINH PROFIT FACTOR
    # ======================================

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss

    elif gross_profit > 0:
        profit_factor = float("inf")

    else:
        profit_factor = 0.0

    # ======================================
    # 6. TINH CAC CHI SO
    # ======================================

    total_closed = len(closed_trades)

    total_winning = len(winning_trades)

    total_losing = len(losing_trades)

    win_rate = (
        total_winning / total_closed * 100
        if total_closed > 0
        else 0.0
    )

    average_profit = (
        winning_trades["Profit/Loss"].mean()
        if total_winning > 0
        else 0.0
    )

    average_loss = (
        losing_trades["Profit/Loss"].mean()
        if total_losing > 0
        else 0.0
    )

    realized_pnl = closed_trades[
        "Profit/Loss"
    ].sum()

    unrealized_pnl = open_trades[
        "Unrealized PnL"
    ].sum()

    metrics = {
        "Total Trades": total_closed,
        "Open Positions": len(open_trades),
        "Winning Trades": total_winning,
        "Losing Trades": total_losing,
        "Win Rate (%)": win_rate,
        "Average Profit": average_profit,
        "Average Loss": average_loss,
        "Gross Profit": gross_profit,
        "Gross Loss": gross_loss,
        "Profit Factor": profit_factor,
        "Total Commission": total_commission,
        "Total Slippage": total_slippage,
        "Total Trading Cost": (
            total_commission + total_slippage
        ),
        "Realized PnL": realized_pnl,
        "Unrealized PnL": unrealized_pnl,
        "Total PnL": realized_pnl + unrealized_pnl
    }

    return trade_log, metrics
