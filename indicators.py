"""
indicators.py — Technical Indicator Engine
============================================
Computes 10+ technical indicators on OHLCV DataFrames using vectorized
pandas and numpy operations. Zero API calls — all computation is local.

Usage:
    from indicators import compute_indicators
    df = compute_indicators(df)

Input DataFrame must contain columns: open, high, low, close, volume
Output DataFrame has all original columns plus indicator columns appended.
"""

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index using exponential moving average of gains/losses.

    Uses EMA (adjust=False) for the smoothing — NOT simple moving average.
    This matches the original Wilder smoothing method.

    Args:
        close: Series of closing prices.
        period: Lookback period (default 14).

    Returns:
        Series of RSI values (0–100).
    """
    delta = close.diff()
    gains = delta.where(delta > 0, 0.0)
    losses = (-delta).where(delta < 0, 0.0)

    avg_gain = gains.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    # Avoid division by zero
    avg_loss = avg_loss.replace(0, np.nan)
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # When avg_loss is 0 (all gains), RSI = 100
    rsi = rsi.fillna(100.0)
    return rsi


def _macd(close: pd.Series,
          fast: int = 12,
          slow: int = 26,
          signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Moving Average Convergence Divergence.

    Args:
        close: Series of closing prices.
        fast: Fast EMA period (default 12).
        slow: Slow EMA period (default 26).
        signal: Signal line EMA period (default 9).

    Returns:
        Tuple of (macd_line, signal_line, histogram).
    """
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


def _bollinger_bands(close: pd.Series,
                     period: int = 20,
                     num_std: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Bollinger Bands with %B position indicator.

    Args:
        close: Series of closing prices.
        period: Rolling window period (default 20).
        num_std: Number of standard deviations (default 2).

    Returns:
        Tuple of (upper_band, middle_band, lower_band, percent_b).
    """
    middle = close.rolling(window=period).mean()
    std = close.rolling(window=period).std()

    upper = middle + (num_std * std)
    lower = middle - (num_std * std)

    # %B: where price sits within the bands (0 = lower, 1 = upper)
    band_width = upper - lower
    band_width = band_width.replace(0, np.nan)
    percent_b = (close - lower) / band_width

    return upper, middle, lower, percent_b


def _stochastic(high: pd.Series,
                low: pd.Series,
                close: pd.Series,
                k_period: int = 14,
                d_period: int = 3) -> tuple[pd.Series, pd.Series]:
    """
    Stochastic Oscillator (%K and %D).

    Args:
        high: Series of high prices.
        low: Series of low prices.
        close: Series of closing prices.
        k_period: %K lookback period (default 14).
        d_period: %D smoothing period (default 3).

    Returns:
        Tuple of (stoch_k, stoch_d).
    """
    lowest_low = low.rolling(window=k_period).min()
    highest_high = high.rolling(window=k_period).max()

    # Avoid division by zero when highest_high == lowest_low
    price_range = highest_high - lowest_low
    price_range = price_range.replace(0, np.nan)

    stoch_k = ((close - lowest_low) / price_range) * 100.0
    stoch_d = stoch_k.rolling(window=d_period).mean()

    return stoch_k, stoch_d


def _ema(close: pd.Series, span: int) -> pd.Series:
    """
    Exponential Moving Average with adjust=False for recursive EMA.

    Args:
        close: Series of closing prices.
        span: EMA span period.

    Returns:
        Series of EMA values.
    """
    return close.ewm(span=span, adjust=False).mean()


def _atr(high: pd.Series,
         low: pd.Series,
         close: pd.Series,
         period: int = 14) -> pd.Series:
    """
    Average True Range.

    True Range = max of:
        (High - Low),
        abs(High - Previous Close),
        abs(Low - Previous Close)

    ATR is the rolling mean of True Range.

    Args:
        high: Series of high prices.
        low: Series of low prices.
        close: Series of closing prices.
        period: ATR period (default 14).

    Returns:
        Series of ATR values.
    """
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=period).mean()

    return atr


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """
    On-Balance Volume.

    OBV accumulates volume based on price direction:
        Price up   → add volume
        Price down → subtract volume
        No change  → add nothing

    Args:
        close: Series of closing prices.
        volume: Series of volume data.

    Returns:
        Series of cumulative OBV values.
    """
    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * volume).cumsum()
    return obv


def _williams_r(high: pd.Series,
                low: pd.Series,
                close: pd.Series,
                period: int = 14) -> pd.Series:
    """
    Williams %R oscillator.

    Ranges from -100 (oversold) to 0 (overbought).

    Args:
        high: Series of high prices.
        low: Series of low prices.
        close: Series of closing prices.
        period: Lookback period (default 14).

    Returns:
        Series of Williams %R values (-100 to 0).
    """
    highest_high = high.rolling(window=period).max()
    lowest_low = low.rolling(window=period).min()

    price_range = highest_high - lowest_low
    price_range = price_range.replace(0, np.nan)

    wr = -100.0 * (highest_high - close) / price_range
    return wr


def _cci(high: pd.Series,
         low: pd.Series,
         close: pd.Series,
         period: int = 20) -> pd.Series:
    """
    Commodity Channel Index.

    CCI = (Typical Price - SMA of TP) / (0.015 × Mean Absolute Deviation)

    Args:
        high: Series of high prices.
        low: Series of low prices.
        close: Series of closing prices.
        period: CCI period (default 20).

    Returns:
        Series of CCI values.
    """
    typical_price = (high + low + close) / 3.0
    sma_tp = typical_price.rolling(window=period).mean()

    # Mean Absolute Deviation (MAD)
    mad = typical_price.rolling(window=period).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
    )

    # Avoid division by zero
    mad = mad.replace(0, np.nan)
    cci = (typical_price - sma_tp) / (0.015 * mad)

    return cci


def _volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """
    Volume ratio relative to N-day moving average.

    A value of 2.0 means today's volume is 2× the 20-day average.

    Args:
        volume: Series of volume data.
        period: Rolling average period (default 20).

    Returns:
        Series of volume ratio values.
    """
    avg_volume = volume.rolling(window=period).mean()
    avg_volume = avg_volume.replace(0, np.nan)
    return volume / avg_volume


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all technical indicators on an OHLCV DataFrame.

    Adds 20+ indicator columns to the DataFrame without modifying
    the original OHLCV columns. Drops rows with NaN values at the end
    to ensure all indicators have valid values.

    Args:
        df: DataFrame with columns: open, high, low, close, volume
            Must be sorted by date ascending.

    Returns:
        DataFrame with all original columns plus indicator columns.
        Rows with NaN indicator values are dropped.

    Raises:
        ValueError: If required OHLCV columns are missing.
    """
    # ── Validate input ─────────────────────────────────────────────────────
    required = {"open", "high", "low", "close", "volume"}
    # Normalize column names for matching
    col_map = {c.lower().strip(): c for c in df.columns}
    missing = required - set(col_map.keys())
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Work on a copy to avoid modifying the original
    df = df.copy()

    # Normalize column names to lowercase
    df.columns = df.columns.str.lower().str.strip()

    # Ensure numeric types
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # ── RSI (14) ───────────────────────────────────────────────────────────
    df["rsi"] = _rsi(close, period=14)

    # ── MACD (12, 26, 9) ──────────────────────────────────────────────────
    df["macd_line"], df["macd_signal"], df["macd_histogram"] = _macd(
        close, fast=12, slow=26, signal=9
    )

    # ── Bollinger Bands (20, 2σ) ──────────────────────────────────────────
    df["bb_upper"], df["bb_middle"], df["bb_lower"], df["bb_pct_b"] = _bollinger_bands(
        close, period=20, num_std=2.0
    )

    # ── Stochastic (14, 3) ────────────────────────────────────────────────
    df["stoch_k"], df["stoch_d"] = _stochastic(
        high, low, close, k_period=14, d_period=3
    )

    # ── EMAs (9, 20, 50, 200) ─────────────────────────────────────────────
    for span in [9, 20, 50, 200]:
        df[f"ema_{span}"] = _ema(close, span=span)

    # ── ATR (14) ──────────────────────────────────────────────────────────
    df["atr"] = _atr(high, low, close, period=14)

    # ── OBV ───────────────────────────────────────────────────────────────
    df["obv"] = _obv(close, volume)

    # ── Williams %R (14) ──────────────────────────────────────────────────
    df["williams_r"] = _williams_r(high, low, close, period=14)

    # ── CCI (20) ──────────────────────────────────────────────────────────
    df["cci"] = _cci(high, low, close, period=20)

    # ── Volume Ratio (20) ─────────────────────────────────────────────────
    df["volume_ratio"] = _volume_ratio(volume, period=20)

    # ── Drop NaN rows ─────────────────────────────────────────────────────
    # Indicators with the longest lookback (EMA 200) create the most NaNs.
    # Drop all rows where any indicator column is NaN.
    indicator_cols = [
        "rsi",
        "macd_line", "macd_signal", "macd_histogram",
        "bb_upper", "bb_middle", "bb_lower", "bb_pct_b",
        "stoch_k", "stoch_d",
        "ema_9", "ema_20", "ema_50", "ema_200",
        "atr",
        "obv",
        "williams_r",
        "cci",
        "volume_ratio",
    ]

    df.dropna(subset=indicator_cols, inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df
