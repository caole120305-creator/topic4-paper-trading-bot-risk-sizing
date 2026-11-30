import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

PAPER_URL = "https://paper-api.alpaca.markets"


@dataclass
class TradingConfig:                         # tr.4
    api_key: str
    api_secret: str
    max_position_size: float = 1000.0
    risk_per_trade: float = 0.02
    symbols: Optional[List[str]] = None
    base_url: str = PAPER_URL                # [KHAC bai bao] chi Paper

    def __post_init__(self):
        if "paper-api" not in self.base_url:
            raise ValueError("Chi duoc dung Alpaca Paper Trading (paper-api.alpaca.markets).")


class PortfolioManager:
    """Quan ly vi the va tinh toan rui ro (tr.4)."""

    def __init__(self, api, config: TradingConfig):
        self.api = api
        self.config = config

    def get_buying_power(self) -> float:
        """Tien co the dung de mua (bai bao tr.6 goi ham nay)."""
        return float(self.api.get_account().buying_power)

    def get_equity(self) -> float:
        """Tong tai san (bai bao tr.10: account.equity)."""
        return float(self.api.get_account().equity)

    def get_positions(self) -> Dict[str, float]:
        """{symbol: qty} -- dung nhu tr.8: current_positions.get(symbol, 0)."""
        return {p.symbol: float(p.qty) for p in self.api.list_positions()}

    def calculate_position_size(self, price: float, risk_amount: float = None) -> int:
        """NGUYEN VAN logic bai bao tr.6."""
        if risk_amount is None:
            buying_power = self.get_buying_power()
            risk_amount = min(buying_power * self.config.risk_per_trade,
                              self.config.max_position_size)
        return max(1, int(risk_amount / price))


def run_account_demo() -> None:
    """Demo CHI DOC (khong dat lenh): in so du, vi the, va so co phieu se mua theo cong thuc tr.6"""
    import alpaca_trade_api as tradeapi
    from alpaca_trade_api.rest import TimeFrame
    from datetime import datetime, timedelta

    cfg = TradingConfig(
        api_key=os.getenv("ALPACA_API_KEY"),
        api_secret=os.getenv("ALPACA_API_SECRET"),
        symbols=["AAPL", "GOOGL", "MSFT", "TSLA", "NVDA"],
    )
    api = tradeapi.REST(cfg.api_key, cfg.api_secret, base_url=cfg.base_url)
    pm = PortfolioManager(api, cfg)

    print(f"Equity       : {pm.get_equity():,.2f}")
    print(f"Buying power : {pm.get_buying_power():,.2f}")
    print(f"Vi the       : {pm.get_positions() or '(chua co)'}")

    end = datetime.now() - timedelta(days=1)
    start = end - timedelta(days=10)
    for s in cfg.symbols:
        try:
            bars = api.get_bars(s, TimeFrame.Day, start=start.strftime("%Y-%m-%d"),
                                end=end.strftime("%Y-%m-%d"), adjustment="all").df
            price = float(bars["close"].iloc[-1])
            print(f"{s}: gia dong cua gan nhat {price:.2f} -> mua {pm.calculate_position_size(price)} co phieu")
        except Exception as exc:
            print(f"{s}: khong lay duoc gia ({exc})")


if __name__ == "__main__":
    run_account_demo()