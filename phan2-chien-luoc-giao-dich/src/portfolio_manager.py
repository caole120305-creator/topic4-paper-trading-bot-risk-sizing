
from src.trading_config import TradingConfig


class PortfolioManager:
    """
    Quan ly von, vi the va kich thuoc lenh giao dich.
    """

    def __init__(self, config: TradingConfig):
        self.config = config

        # Von ban dau
        self.cash = config.initial_capital

        # Cac vi the dang nam giu
        # Vi du: {"AAPL": 10}
        self.positions = {}

    def get_buying_power(self) -> float:
        """
        Tra ve so von kha dung.
        """
        return self.cash

    def get_positions(self) -> dict:
        """
        Tra ve danh sach vi the hien tai.
        """
        return self.positions.copy()

    def calculate_position_size(
        self,
        price: float,
        risk_amount: float = None
    ) -> int:
        """
        Tinh so luong co phieu co the mua.

        Risk per trade mac dinh: 2% buying power.
        """

        if price <= 0:
            raise ValueError("Gia co phieu phai lon hon 0")

        buying_power = self.get_buying_power()

        if risk_amount is None:
            risk_amount = (
                buying_power * self.config.risk_per_trade
            )

            if self.config.max_position_size is not None:
                risk_amount = min(
                    risk_amount,
                    self.config.max_position_size
                )

        # Khong cho phep vuot von kha dung
        risk_amount = min(risk_amount, buying_power)

        # Khong ep mua toi thieu 1 co phieu
        quantity = int(risk_amount / price)

        return max(0, quantity)

    def buy(
        self,
        symbol: str,
        quantity: int,
        price: float
    ) -> bool:
        """
        Mua co phieu va cap nhat so du, vi the.
        """

        if quantity <= 0 or price <= 0:
            return False

        cost = quantity * price

        # Kiem tra kha nang thanh toan
        if cost > self.cash:
            return False

        self.cash -= cost

        self.positions[symbol] = (
            self.positions.get(symbol, 0) + quantity
        )

        return True

    def sell(
        self,
        symbol: str,
        quantity: int,
        price: float
    ) -> bool:
        """
        Ban co phieu va cap nhat so du, vi the.
        """

        if quantity <= 0 or price <= 0:
            return False

        current_quantity = self.positions.get(symbol, 0)

        # Khong cho phep ban nhieu hon so co phieu dang co
        if quantity > current_quantity:
            return False

        revenue = quantity * price

        self.cash += revenue

        remaining_quantity = current_quantity - quantity

        if remaining_quantity == 0:
            del self.positions[symbol]
        else:
            self.positions[symbol] = remaining_quantity

        return True
