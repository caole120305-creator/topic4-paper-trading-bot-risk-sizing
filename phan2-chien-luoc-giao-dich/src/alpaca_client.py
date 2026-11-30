
import os

from dotenv import load_dotenv
from alpaca.trading.client import TradingClient


class AlpacaClient:
    """
    Quan ly ket noi voi tai khoan Alpaca Paper Trading.
    """

    def __init__(self):

        # Doc bien moi truong tu file .env
        load_dotenv()

        self.api_key = os.getenv("APCA_API_KEY_ID")
        self.secret_key = os.getenv("APCA_API_SECRET_KEY")

        # Kiem tra API credentials
        if not self.api_key or not self.secret_key:
            raise ValueError(
                "Khong tim thay API Key hoac Secret Key trong file .env"
            )

        # Ket noi tai khoan Paper Trading
        self.client = TradingClient(
            api_key=self.api_key,
            secret_key=self.secret_key,
            paper=True
        )

    def get_account(self):
        """
        Lay thong tin tai khoan Alpaca.
        """
        return self.client.get_account()

    def check_connection(self):
        """
        Kiem tra ket noi voi Alpaca.
        """

        try:
            account = self.get_account()

            return {
                "connected": True,
                "status": account.status,
                "currency": account.currency,
                "cash": float(account.cash),
                "buying_power": float(account.buying_power),
                "portfolio_value": float(account.portfolio_value)
            }

        except Exception as error:
            return {
                "connected": False,
                "error": str(error)
            }
