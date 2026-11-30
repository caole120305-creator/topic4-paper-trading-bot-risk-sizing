
import sys
import unittest
from pathlib import Path
from datetime import datetime
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from src.trading_bot import TradingBot
from src.trading_config import TradingConfig
from src.trading_signal import TradingSignal


class TestSignalGroup(unittest.TestCase):

    def setUp(self):
        self.bot = TradingBot(TradingConfig())
        self.bot.start()

        # Gia lap OrderManager de khong gui lenh giao dich that
        self.patcher = patch.object(
            self.bot.order_manager,
            "submit_order",
            return_value=True
        )

        self.mock_submit = self.patcher.start()

    def tearDown(self):
        self.patcher.stop()

    def create_signal(self, action="BUY", confidence=0.7):
        return TradingSignal(
            symbol="AAPL",
            action=action,
            price=250.0,
            quantity=1,
            timestamp=datetime.now(),
            confidence=confidence
        )

    def test_single_signal_070(self):
        signals = [self.create_signal(confidence=0.7)]

        result = self.bot.execute_signal_group(
            "AAPL", "BUY", signals
        )

        self.assertTrue(result)
        self.mock_submit.assert_called_once()

    def test_average_exactly_050(self):
        signals = [
            self.create_signal(confidence=0.7),
            self.create_signal(confidence=0.3)
        ]

        result = self.bot.execute_signal_group(
            "AAPL", "BUY", signals
        )

        self.assertTrue(result)
        self.mock_submit.assert_called_once()

    def test_average_below_050(self):
        signals = [
            self.create_signal(confidence=0.4),
            self.create_signal(confidence=0.3)
        ]

        result = self.bot.execute_signal_group(
            "AAPL", "BUY", signals
        )

        self.assertFalse(result)
        self.mock_submit.assert_not_called()

    def test_missing_confidence(self):
        signals = [
            self.create_signal(confidence=0.7),
            self.create_signal(confidence=None)
        ]

        result = self.bot.execute_signal_group(
            "AAPL", "BUY", signals
        )

        self.assertFalse(result)
        self.mock_submit.assert_not_called()

    def test_different_actions(self):
        signals = [
            self.create_signal(action="BUY", confidence=0.7),
            self.create_signal(action="SELL", confidence=0.8)
        ]

        result = self.bot.execute_signal_group(
            "AAPL", "BUY", signals
        )

        self.assertFalse(result)
        self.mock_submit.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
