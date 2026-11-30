
import pandas as pd


def calculate_cutler_rsi(data: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Cutler RSI:
    Su dung SMA de tinh trung binh Gain va Loss.
    """

    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50)
    rsi = rsi.mask((avg_gain > 0) & (avg_loss == 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)

    return rsi.rename("RSI_Cutler")


def calculate_wilder_rsi(data: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Wilder RSI chuan:

    - Khoi tao Average Gain va Average Loss bang SMA
      cua period bien dong gia dau tien.
    - Cac phien tiep theo su dung Wilder Smoothing:
      Average_t = (Average_(t-1) * (period - 1) + Value_t) / period.
    """

    if period <= 0:
        raise ValueError("period phai lon hon 0")

    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = pd.Series(float("nan"), index=data.index, dtype="float64")
    avg_loss = pd.Series(float("nan"), index=data.index, dtype="float64")

    # Can period bien dong gia de khoi tao RSI.
    if len(data) > period:

        # Khoi tao bang SMA cua period bien dong dau tien.
        avg_gain.iloc[period] = gain.iloc[1:period + 1].mean()
        avg_loss.iloc[period] = loss.iloc[1:period + 1].mean()

        # Wilder smoothing cho cac phien tiep theo.
        for i in range(period + 1, len(data)):

            avg_gain.iloc[i] = (
                avg_gain.iloc[i - 1] * (period - 1)
                + gain.iloc[i]
            ) / period

            avg_loss.iloc[i] = (
                avg_loss.iloc[i - 1] * (period - 1)
                + loss.iloc[i]
            ) / period

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    # Xu ly cac truong hop bien.
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50)
    rsi = rsi.mask((avg_gain > 0) & (avg_loss == 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)

    return rsi.rename("RSI_Wilder")
