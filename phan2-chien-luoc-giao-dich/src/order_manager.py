
from datetime import datetime

from src.portfolio_manager import PortfolioManager
from src.trading_signal import TradingSignal


class OrderManager:
    """
    Tiep nhan va xu ly cac lenh giao dich.
    """

    def __init__(self, portfolio_manager: PortfolioManager):
        self.portfolio_manager = portfolio_manager

        # Luu lich su cac lenh da xu ly
        self.order_history = []

    def submit_order(self, signal: TradingSignal) -> bool:
        """
        Xu ly lenh BUY hoac SELL dua tren TradingSignal.
        """

        if signal.quantity <= 0:
            return False

        if signal.price <= 0:
            return False

        action = signal.action.upper()

        if action == "BUY":
            success = self.portfolio_manager.buy(
                signal.symbol,
                signal.quantity,
                signal.price
            )

        elif action == "SELL":
            success = self.portfolio_manager.sell(
                signal.symbol,
                signal.quantity,
                signal.price
            )

        else:
            return False

        if success:
            self.order_history.append({
                "symbol": signal.symbol,
                "action": action,
                "quantity": signal.quantity,
                "price": signal.price,
                "timestamp": datetime.now()
            })

        return success

    def get_order_history(self) -> list:
        """
        Tra ve lich su lenh giao dich.
        """
        return self.order_history.copy()
