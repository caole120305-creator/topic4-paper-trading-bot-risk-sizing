
from datetime import datetime
from typing import List

from src.trading_config import TradingConfig
from src.trading_signal import TradingSignal
from src.portfolio_manager import PortfolioManager
from src.order_manager import OrderManager


class TradingBot:
    """
    Bo dieu khien trung tam cua he thong Paper Trading Bot.
    """

    def __init__(self, config: TradingConfig):

        self.config = config

        # Khoi tao quan ly danh muc
        self.portfolio_manager = PortfolioManager(config)

        # Khoi tao quan ly lenh
        self.order_manager = OrderManager(
            self.portfolio_manager
        )

        # Trang thai bot
        self.is_running = False

    def start(self):
        """
        Khoi dong bot.
        """
        self.is_running = True
        print("TRADING BOT STARTED")

    def stop(self):
        """
        Dung bot.
        """
        self.is_running = False
        print("TRADING BOT STOPPED")

    def process_signal(self, signal: TradingSignal) -> bool:
        """
        Tiep nhan va xu ly mot tin hieu giao dich.
        """

        if not self.is_running:
            print("Bot is not running.")
            return False

        if signal.confidence is not None:
            if signal.confidence < self.config.confidence_threshold:
                print("Signal confidence is too low.")
                return False

        result = self.order_manager.submit_order(signal)

        if result:
            print(
                f"Order executed: {signal.action} "
                f"{signal.quantity} {signal.symbol} "
                f"at {signal.price}"
            )
        else:
            print("Order execution failed.")

        return result
    def execute_signal_group(
        self,
        symbol: str,
        action: str,
        signals: List[TradingSignal]
    ) -> bool:
        """
        Gop nhieu tin hieu cung ma co phieu va cung hanh dong.

        Tinh Confidence trung binh cua nhom.
        Neu Confidence trung binh dat nguong,
        chi thuc hien mot lenh dai dien.
        """

        # 1. Kiem tra danh sach tin hieu
        if not signals:
            print("Signal group is empty.")
            return False

        action = action.upper()
        symbol = symbol.upper()

        # 2. Kiem tra cac tin hieu co cung ma va hanh dong
        for signal in signals:
            if signal.symbol.upper() != symbol:
                print("Signal symbol does not match group symbol.")
                return False

            if signal.action.upper() != action:
                print("Signal action does not match group action.")
                return False

        # 3. Kiem tra Confidence
        confidences = []

        for signal in signals:
            if signal.confidence is None:
                print("Signal group contains missing confidence.")
                return False

            confidences.append(signal.confidence)

        # 4. Tinh Confidence trung binh
        avg_confidence = sum(confidences) / len(confidences)

        print(f"Signal group: {symbol} - {action}")
        print(f"Number of signals: {len(signals)}")
        print(f"Average confidence: {avg_confidence:.2f}")

        # 5. Loc theo nguong Confidence
        if avg_confidence < self.config.confidence_threshold:
            print("Signal group rejected: confidence is too low.")
            return False

        # 6. Tao mot tin hieu dai dien cho ca nhom
        first_signal = signals[0]

        grouped_signal = TradingSignal(
            symbol=symbol,
            action=action,
            price=first_signal.price,
            quantity=first_signal.quantity,
            timestamp=first_signal.timestamp,
            confidence=avg_confidence
        )

        # 7. Chi xu ly mot lenh cho ca nhom
        print("Signal group accepted.")
        return self.process_signal(grouped_signal)

    def process_signals(
        self,
        signals: List[TradingSignal]
    ) -> int:
        """
        Xu ly nhieu tin hieu giao dich.
        Tra ve so lenh thanh cong.
        """

        successful_orders = 0

        for signal in signals:
            if self.process_signal(signal):
                successful_orders += 1

        return successful_orders

    def get_portfolio(self) -> dict:
        """
        Lay thong tin danh muc hien tai.
        """

        return {
            "cash": self.portfolio_manager.get_buying_power(),
            "positions": self.portfolio_manager.get_positions()
        }

    def get_order_history(self) -> list:
        """
        Lay lich su giao dich.
        """
        return self.order_manager.get_order_history()
