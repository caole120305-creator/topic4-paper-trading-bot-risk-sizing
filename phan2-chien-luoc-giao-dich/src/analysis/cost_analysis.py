
from dataclasses import dataclass


@dataclass
class TradingCostConfig:
    """
    Cau hinh chi phi giao dich.

    commission_rate:
        Ty le phi moi chieu giao dich.
        Vi du 0.001 = 0.1%.

    slippage_rate:
        Ty le truot gia moi chieu giao dich.
        Vi du 0.001 = 0.1%.
    """

    commission_rate: float = 0.001
    slippage_rate: float = 0.001


class CostAnalyzer:
    """
    Tinh toan Commission va Slippage cho giao dich.
    """

    def __init__(
        self,
        config: TradingCostConfig = None
    ):

        self.config = (
            config
            if config is not None
            else TradingCostConfig()
        )

        if self.config.commission_rate < 0:
            raise ValueError(
                "Commission rate khong duoc am."
            )

        if self.config.slippage_rate < 0:
            raise ValueError(
                "Slippage rate khong duoc am."
            )

    # ======================================
    # 1. TINH GIA KHOP LENH SAU TRUOT GIA
    # ======================================

    def calculate_execution_price(
        self,
        market_price: float,
        action: str
    ) -> float:

        if market_price <= 0:
            raise ValueError(
                "Gia thi truong phai lon hon 0."
            )

        action = action.upper()

        if action == "BUY":

            execution_price = (
                market_price
                * (1 + self.config.slippage_rate)
            )

        elif action == "SELL":

            execution_price = (
                market_price
                * (1 - self.config.slippage_rate)
            )

        else:
            raise ValueError(
                "Action chi duoc la BUY hoac SELL."
            )

        return execution_price

    # ======================================
    # 2. TINH COMMISSION
    # ======================================

    def calculate_commission(
        self,
        quantity: float,
        execution_price: float
    ) -> float:

        if quantity < 0:
            raise ValueError(
                "Quantity khong duoc am."
            )

        if execution_price < 0:
            raise ValueError(
                "Execution price khong duoc am."
            )

        trade_value = quantity * execution_price

        commission = (
            trade_value
            * self.config.commission_rate
        )

        return commission

    # ======================================
    # 3. TINH TONG CHI PHI GIAO DICH
    # ======================================

    def calculate_total_cost(
        self,
        quantity: float,
        market_price: float,
        action: str
    ) -> dict:

        execution_price = self.calculate_execution_price(
            market_price,
            action
        )

        commission = self.calculate_commission(
            quantity,
            execution_price
        )

        slippage_cost = abs(
            execution_price - market_price
        ) * quantity

        total_cost = commission + slippage_cost

        return {
            "Action": action.upper(),
            "Market Price": market_price,
            "Execution Price": execution_price,
            "Quantity": quantity,
            "Trade Value": quantity * execution_price,
            "Commission": commission,
            "Slippage Cost": slippage_cost,
            "Total Cost": total_cost
        }
