
import os
import csv
import time
import argparse
import logging
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from config import (
    API_KEY,
    API_SECRET,
    PAPER,
    WATCHLIST,
    FAST_MA,
    SLOW_MA,
    RSI_PERIOD,
    ORDER_QTY,
    MAX_POSITION_QTY,
)

# ============================================================
# CONFIG
# ============================================================

NY = ZoneInfo("America/New_York")
UTC = timezone.utc

RESULTS_DIR = "results"

SIGNALS_FILE = os.path.join(RESULTS_DIR, "signals.csv")
TRADES_FILE = os.path.join(RESULTS_DIR, "trades.csv")
ORDERS_FILE = os.path.join(RESULTS_DIR, "orders.csv")
POSITIONS_FILE = os.path.join(RESULTS_DIR, "positions.csv")
EQUITY_FILE = os.path.join(RESULTS_DIR, "equity_curve.csv")

# BOATS free-plan historical data is delayed.
OVERNIGHT_DELAY_MINUTES = 17

# Reject old data instead of generating stale signals.
MAX_OVERNIGHT_AGE_MINUTES = 25
MAX_DAY_AGE_MINUTES = 5

# Maximum historical bars requested.
MAX_BARS = 10000

# Limit order price buffer.
LIMIT_BUFFER = 0.001

os.makedirs(RESULTS_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("PaperTradingBot")

if not API_KEY or not API_SECRET:
    raise ValueError(
        "Thiếu APCA_API_KEY_ID hoặc APCA_API_SECRET_KEY trong .env"
    )

if not PAPER:
    raise ValueError(
        "Bot này được cấu hình chỉ chạy Paper Trading. "
        "Hãy đặt PAPER=True trong config.py."
    )

# ============================================================
# ALPACA CLIENTS
# ============================================================

trading_client = TradingClient(
    API_KEY,
    API_SECRET,
    paper=True,
)

data_client = StockHistoricalDataClient(
    API_KEY,
    API_SECRET,
)

# Lưu nến đã xử lý để không tính tín hiệu lặp.
processed_bars = {}


# ============================================================
# CSV
# ============================================================

def write_csv(path, headers, row):
    exists = os.path.exists(path)

    with open(
        path,
        "a",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=headers,
        )

        if not exists or os.path.getsize(path) == 0:
            writer.writeheader()

        writer.writerow(row)


def log_signal(
    symbol,
    bar_time,
    close,
    ma_fast,
    ma_slow,
    rsi,
    signal,
    reason,
):
    write_csv(
        SIGNALS_FILE,
        [
            "timestamp_utc",
            "symbol",
            "bar_time",
            "close",
            "daily_ma20",
            "daily_ma50",
            "minute_rsi14",
            "signal",
            "reason",
        ],
        {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "symbol": symbol,
            "bar_time": str(bar_time),
            "close": round(float(close), 4),
            "daily_ma20": round(float(ma_fast), 4),
            "daily_ma50": round(float(ma_slow), 4),
            "minute_rsi14": round(float(rsi), 2),
            "signal": signal,
            "reason": reason,
        },
    )


def log_order(order):
    write_csv(
        ORDERS_FILE,
        [
            "timestamp_utc",
            "symbol",
            "side",
            "qty",
            "type",
            "status",
            "limit_price",
            "order_id",
        ],
        {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "symbol": order.symbol,
            "side": str(order.side),
            "qty": order.qty,
            "type": str(order.type),
            "status": str(order.status),
            "limit_price": order.limit_price,
            "order_id": str(order.id),
        },
    )


def log_trade(symbol, side, qty, price, order_id):
    write_csv(
        TRADES_FILE,
        [
            "timestamp_utc",
            "symbol",
            "side",
            "qty",
            "reference_price",
            "order_id",
        ],
        {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "symbol": symbol,
            "side": str(side),
            "qty": qty,
            "reference_price": price,
            "order_id": str(order_id),
        },
    )


# ============================================================
# INDICATORS
# ============================================================

def calculate_rsi(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False,
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False,
    ).mean()

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100,
    )

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain == 0),
        50,
    )

    return rsi


# ============================================================
# MARKET SESSION
# ============================================================

def get_session():
    now = datetime.now(NY)

    weekday = now.weekday()
    current_time = now.time()

    t0400 = datetime.strptime("04:00", "%H:%M").time()
    t0930 = datetime.strptime("09:30", "%H:%M").time()
    t1600 = datetime.strptime("16:00", "%H:%M").time()
    t2000 = datetime.strptime("20:00", "%H:%M").time()

    if weekday == 5:
        return "CLOSED"

    if weekday == 6:
        return "OVERNIGHT" if current_time >= t2000 else "CLOSED"

    if weekday == 4 and current_time >= t2000:
        return "CLOSED"

    if current_time >= t2000 or current_time < t0400:
        return "OVERNIGHT"

    if t0400 <= current_time < t0930:
        return "PRE_MARKET"

    if t0930 <= current_time < t1600:
        try:
            if trading_client.get_clock().is_open:
                return "REGULAR"
        except Exception:
            logger.exception("Không lấy được market clock")

        return "CLOSED"

    if t1600 <= current_time < t2000:
        return "AFTER_HOURS"

    return "CLOSED"


# ============================================================
# DATA REQUEST
# ============================================================

class DataUnavailable(Exception):
    """Không có dữ liệu mới đủ điều kiện."""


def get_bars(
    symbol,
    timeframe,
    start,
    end,
    feed,
    limit=MAX_BARS,
):
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=timeframe,
        start=start,
        end=end,
        limit=limit,
        feed=feed,
    )

    result = data_client.get_stock_bars(request)

    df = result.df

    if df.empty:
        return pd.DataFrame()

    # Alpaca can return a MultiIndex:
    # (symbol, timestamp).
    if isinstance(df.index, pd.MultiIndex):
        try:
            df = df.xs(symbol, level=0)
        except KeyError:
            return pd.DataFrame()

    df = df.sort_index()

    # Remove duplicate timestamps.
    df = df[~df.index.duplicated(keep="last")]

    return df


# ============================================================
# DAILY TREND
# ============================================================

def get_daily_trend(symbol):
    now = datetime.now(UTC)

    daily = get_bars(
        symbol=symbol,
        timeframe=TimeFrame.Day,
        start=now - timedelta(days=180),
        end=now,
        feed=DataFeed.IEX,
        limit=MAX_BARS,
    )

    if daily.empty:
        raise DataUnavailable(
            f"{symbol}: Không có dữ liệu nến ngày"
        )

    if len(daily) < SLOW_MA:
        raise DataUnavailable(
            f"{symbol}: Không đủ dữ liệu để tính MA{SLOW_MA}"
        )

    # Only use completed daily candles.
    today_ny = datetime.now(NY).date()

    dates = (
        pd.to_datetime(daily.index, utc=True)
        .tz_convert(NY)
        .date
    )

    daily = daily.loc[
        [d < today_ny for d in dates]
    ].copy()

    if len(daily) < SLOW_MA:
        raise DataUnavailable(
            f"{symbol}: Không đủ nến ngày đã hoàn thành"
        )

    daily["ma_fast"] = daily["close"].rolling(
        FAST_MA
    ).mean()

    daily["ma_slow"] = daily["close"].rolling(
        SLOW_MA
    ).mean()

    latest = daily.iloc[-1]

    return (
        float(latest["ma_fast"]),
        float(latest["ma_slow"]),
        daily.index[-1],
    )


# ============================================================
# MINUTE DATA
# ============================================================

def get_minute_data(symbol, session):
    now = datetime.now(UTC)

    if session == "OVERNIGHT":
        # Free plan: historical BOATS must end at least
        # 15 minutes before current time.
        end = (
            now.replace(second=0, microsecond=0)
            - timedelta(minutes=OVERNIGHT_DELAY_MINUTES)
        )

        feed = DataFeed.BOATS
        max_age = MAX_OVERNIGHT_AGE_MINUTES

        # Only request recent data.
        start = end - timedelta(hours=8)

    else:
        # IEX provides current data without the BOATS
        # historical subscription restriction.
        end = now.replace(second=0, microsecond=0)

        feed = DataFeed.IEX
        max_age = MAX_DAY_AGE_MINUTES

        # Include enough data to calculate RSI.
        start = end - timedelta(days=5)

    minute = get_bars(
        symbol=symbol,
        timeframe=TimeFrame.Minute,
        start=start,
        end=end,
        feed=feed,
        limit=MAX_BARS,
    )

    if minute.empty:
        raise DataUnavailable(
            f"{symbol}: Không có nến phút từ feed {feed}"
        )

    minute = minute.dropna(subset=["close"]).copy()
    minute = minute.sort_index()

    if len(minute) < RSI_PERIOD + 2:
        raise DataUnavailable(
            f"{symbol}: Không đủ nến để tính RSI{RSI_PERIOD}"
        )

    latest_time = pd.Timestamp(minute.index[-1])

    if latest_time.tzinfo is None:
        latest_time = latest_time.tz_localize("UTC")

    latest_time = latest_time.tz_convert("UTC")

    age_minutes = (
        datetime.now(UTC) - latest_time.to_pydatetime()
    ).total_seconds() / 60

    if age_minutes < 0:
        raise DataUnavailable(
            f"{symbol}: Thời gian nến nằm trong tương lai"
        )

    if age_minutes > max_age:
        raise DataUnavailable(
            f"{symbol}: Nến gần nhất cũ {age_minutes:.1f} phút; "
            f"giới hạn {max_age} phút. Bỏ qua mã này."
        )

    minute["rsi"] = calculate_rsi(
        minute["close"],
        RSI_PERIOD,
    )

    latest = minute.iloc[-1]

    if pd.isna(latest["rsi"]):
        raise DataUnavailable(
            f"{symbol}: RSI chưa đủ dữ liệu"
        )

    return (
        float(latest["close"]),
        float(latest["rsi"]),
        latest_time,
    )


# ============================================================
# ACCOUNT
# ============================================================

def get_account_info():
    account = trading_client.get_account()

    equity = float(account.equity)
    cash = float(account.cash)
    buying_power = float(account.buying_power)

    print(
        f"[ACCOUNT] Equity=${equity:,.2f} | "
        f"Cash=${cash:,.2f} | "
        f"Buying power=${buying_power:,.2f}"
    )

    write_csv(
        EQUITY_FILE,
        [
            "timestamp_utc",
            "equity",
            "cash",
            "buying_power",
        ],
        {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "equity": equity,
            "cash": cash,
            "buying_power": buying_power,
        },
    )

    return account


def get_positions():
    positions = trading_client.get_all_positions()

    position_map = {
        p.symbol: p for p in positions
    }

    print("[POSITIONS]")

    for symbol in WATCHLIST:
        p = position_map.get(symbol)

        if p:
            print(
                f"  {symbol}: qty={p.qty}, "
                f"avg=${p.avg_entry_price}, "
                f"market=${p.current_price}, "
                f"uPnL=${p.unrealized_pl}"
            )
            qty = p.qty
            avg = p.avg_entry_price
            current = p.current_price
            market_value = p.market_value
            unrealized = p.unrealized_pl

        else:
            print(f"  {symbol}: Không có vị thế")

            qty = 0
            avg = 0
            current = 0
            market_value = 0
            unrealized = 0

        write_csv(
            POSITIONS_FILE,
            [
                "timestamp_utc",
                "symbol",
                "qty",
                "avg_entry_price",
                "current_price",
                "market_value",
                "unrealized_pl",
            ],
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "symbol": symbol,
                "qty": qty,
                "avg_entry_price": avg,
                "current_price": current,
                "market_value": market_value,
                "unrealized_pl": unrealized,
            },
        )

    return position_map


def get_open_orders():
    request = GetOrdersRequest(
        status=QueryOrderStatus.OPEN,
        symbols=list(WATCHLIST),
        limit=500,
    )

    return trading_client.get_orders(filter=request)


# ============================================================
# QUOTES
# ============================================================

def get_latest_quote(symbol, session):
    if session == "OVERNIGHT":
        feed = DataFeed.OVERNIGHT
    else:
        feed = DataFeed.IEX

    request = StockLatestQuoteRequest(
        symbol_or_symbols=symbol,
        feed=feed,
    )

    quotes = data_client.get_stock_latest_quote(request)

    quote = quotes[symbol]

    ask = float(quote.ask_price or 0)
    bid = float(quote.bid_price or 0)

    if ask <= 0 or bid <= 0:
        raise DataUnavailable(
            f"{symbol}: Không có báo giá Bid/Ask hợp lệ"
        )

    return ask, bid


# ============================================================
# SIGNAL
# ============================================================

def generate_signal(ma_fast, ma_slow, minute_rsi):

    if ma_fast < ma_slow:
        return "SELL", "Daily MA20 < MA50"

    if minute_rsi > 75:
        return "SELL", "Minute RSI > 75"

    if minute_rsi < 30:
        return "SELL", "Minute RSI < 30"

    if (
        ma_fast > ma_slow
        and 50 <= minute_rsi <= 70
    ):
        return "BUY", "Daily uptrend and minute RSI 50-70"

    return "HOLD", "No valid entry signal"


# ============================================================
# ORDER MANAGEMENT
# ============================================================

def has_open_order(symbol, side, open_orders):
    for order in open_orders:
        if (
            order.symbol == symbol
            and str(order.side).lower() == side.lower()
        ):
            return True

    return False


def place_limit_order(symbol, side, qty, session):
    ask, bid = get_latest_quote(symbol, session)

    if side == OrderSide.BUY:
        reference_price = ask
        limit_price = ask * (1 + LIMIT_BUFFER)
    else:
        reference_price = bid
        limit_price = bid * (1 - LIMIT_BUFFER)

    limit_price = round(limit_price, 2)

    request = LimitOrderRequest(
        symbol=symbol,
        qty=qty,
        side=side,
        time_in_force=TimeInForce.DAY,
        limit_price=limit_price,
        extended_hours=(session != "REGULAR"),
    )

    order = trading_client.submit_order(
        order_data=request
    )

    log_order(order)

    log_trade(
        symbol,
        side,
        qty,
        reference_price,
        order.id,
    )

    print(
        f"[ORDER SENT] {symbol} | {side} | "
        f"qty={qty} | limit=${limit_price:.2f} | "
        f"ID={order.id}"
    )

    return order



def execute_signal(
    symbol,
    signal,
    session,
    positions,
    open_orders,
):
    position = positions.get(symbol)

    position_qty = (
        float(position.qty) if position else 0
    )

    if signal == "BUY":

        # Không mua thêm nếu đang có lệnh BUY chờ khớp.
        if has_open_order(symbol, "buy", open_orders):
            print(
                f"[HOLD] {symbol}: Có lệnh BUY đang chờ"
            )
            return

        # Tính số cổ phiếu còn được phép mua.
        remaining_qty = MAX_POSITION_QTY - position_qty

        if remaining_qty <= 0:
            print(
                f"[HOLD] {symbol}: Đã đạt giới hạn "
                f"{MAX_POSITION_QTY} cổ phiếu"
            )
            return

        # Số lượng mua không vượt quá giới hạn.
        qty_to_buy = min(ORDER_QTY, remaining_qty)

        place_limit_order(
            symbol,
            OrderSide.BUY,
            qty_to_buy,
            session,
        )

    elif signal == "SELL":

        # Không bán nếu không sở hữu cổ phiếu.
        if position_qty <= 0:
            print(
                f"[HOLD] {symbol}: Không có vị thế, "
                "không bán khống"
            )
            return

        # Không gửi lệnh SELL mới nếu đã có lệnh SELL chờ.
        if has_open_order(symbol, "sell", open_orders):
            print(
                f"[HOLD] {symbol}: Có lệnh SELL đang chờ"
            )
            return

        # Chỉ bán số cổ phiếu đang sở hữu.
        place_limit_order(
            symbol,
            OrderSide.SELL,
            position_qty,
            session,
        )

    else:
        print(
            f"[HOLD] {symbol}: Không có tín hiệu giao dịch"
        )

# ============================================================
# MAIN CYCLE
# ============================================================

def run_once(execute=False):

    now_ny = datetime.now(NY)
    session = get_session()

    print("\n" + "=" * 60)
    print("ALPACA PAPER TRADING BOT | AAPL - MSFT - NVDA")
    print(f"Mode: {'EXECUTE' if execute else 'SIGNAL ONLY'}")
    print(f"Session: {session}")
    print(
        f"New York: {now_ny.strftime('%Y-%m-%d %H:%M:%S %Z')}"
    )
    print("=" * 60)

    get_account_info()

    positions = get_positions()

    open_orders = get_open_orders()

    if session == "CLOSED":
        print("[INFO] Thị trường đóng cửa.")
        return

    for symbol in WATCHLIST:

        print(f"\n--- {symbol} ---")

        try:
            # 1. Daily trend.
            daily_fast, daily_slow, daily_time = (
                get_daily_trend(symbol)
            )

            # 2. Completed minute candle and RSI.
            close, minute_rsi, bar_time = (
                get_minute_data(symbol, session)
            )

            # 3. Do not process an identical bar twice.
            previous_bar = processed_bars.get(symbol)

            if previous_bar == bar_time:
                print(
                    f"[SKIP] {symbol}: Nến {bar_time} "
                    "đã xử lý ở chu kỳ trước"
                )
                continue

            # 4. Generate signal.
            signal, reason = generate_signal(
                daily_fast,
                daily_slow,
                minute_rsi,
            )

            print(f"Daily bar={daily_time}")
            print(f"Minute bar={bar_time}")
            print(f"Minute close=${close:.2f}")
            print(f"Daily MA{FAST_MA}=${daily_fast:.2f}")
            print(f"Daily MA{SLOW_MA}=${daily_slow:.2f}")
            print(f"Minute RSI{RSI_PERIOD}={minute_rsi:.2f}")

            print(
                f"[SIGNAL] {symbol}: {signal} | {reason}"
            )

            log_signal(
                symbol,
                bar_time,
                close,
                daily_fast,
                daily_slow,
                minute_rsi,
                signal,
                reason,
            )

            # Mark processed only after successful calculation.
            processed_bars[symbol] = bar_time

            if execute:
                execute_signal(
                    symbol,
                    signal,
                    session,
                    positions,
                    open_orders,
                )

        except DataUnavailable as e:
            print(f"[SKIP] {e}")

        except Exception as e:
            logger.exception(
                "%s: Lỗi xử lý: %s",
                symbol,
                e,
            )

    print("\n[PORTFOLIO AFTER CYCLE]")

    get_account_info()
    get_positions()

    print("\nChu kỳ hoàn tất.")
    print(f"Dữ liệu lưu tại: {RESULTS_DIR}")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Alpaca Paper Trading Bot"
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Gửi lệnh Paper Trading",
    )

    parser.add_argument(
        "--loop",
        action="store_true",
        help="Chạy liên tục",
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=60,
        help="Khoảng cách giữa các chu kỳ, tính bằng giây",
    )

    args = parser.parse_args()

    if args.interval < 10:
        raise ValueError(
            "Interval tối thiểu là 10 giây"
        )

    print("Kết nối Alpaca Paper Trading...")

    account = trading_client.get_account()

    print(
        f"Kết nối thành công | "
        f"Account status={account.status} | "
        f"Equity=${float(account.equity):,.2f}"
    )

    if not args.loop:
        run_once(execute=args.execute)
        return

    print(
        f"\nBot chạy mỗi {args.interval} giây. "
        "Nhấn Ctrl+C để dừng.\n"
    )

    try:
        while True:

            started = time.monotonic()

            run_once(execute=args.execute)

            elapsed = time.monotonic() - started

            sleep_time = max(
                1,
                args.interval - elapsed,
            )

            print(
                f"\nĐợi {sleep_time:.1f} giây "
                "cho chu kỳ tiếp theo...\n"
            )

            time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nĐã dừng bot.")


if __name__ == "__main__":
    main()
