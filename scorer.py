"""
scorer.py — Stock Scoring Engine
==================================
Scores each stock from 0 to 100 across 17 criteria using the latest
candle's indicator values and detected candlestick patterns.

Usage:
    from scorer import score_stock
    score = score_stock(df, patterns)

Input:
    df: DataFrame with all indicator columns (from indicators.py)
    patterns: list of pattern dicts (from candles.py)

Output:
    Integer score from 0 to 100.
"""

import pandas as pd


def score_stock(df: pd.DataFrame, patterns: list[dict]) -> int:
    """
    Score a single stock from 0–100 based on 17 technical criteria.

    Uses only the latest candle (last row) of the indicator DataFrame.
    Score is capped at 100.

    Scoring Table:
        #    Criteria                          Condition                                  Points
        4.1  RSI oversold                      RSI < 35                                   8
        4.2  RSI rising                        RSI > RSI 2 candles ago                    4
        4.3  MACD above signal                 macd_line > macd_signal                    4
        4.4  MACD fresh crossover              macd crossed above signal today             8
        4.5  MACD histogram expanding           hist[-1] > hist[-2] > hist[-3]             4
        4.6  Bollinger %B below 0.2            price near lower band                      8
        4.7  Bollinger squeeze                 bandwidth < 80% of 20-day avg bandwidth    5
        4.8  Stochastic oversold               stoch_K < 25                               6
        4.9  Stochastic crossover              K crossed above D below 70                 8
        4.10 EMA alignment                     price > EMA20 > EMA50                     10
        4.11 EMA golden cross                  EMA9 crossed above EMA20 in last 3 days    7
        4.12 Volume spike                      volume > 1.5x 20-day average               8
        4.13 OBV rising                        OBV[-1] > OBV[-5] > OBV[-10]               5
        4.14 Williams %R oversold              Williams %R < -80                          5
        4.15 CCI oversold                      CCI < -100                                 5
        4.16 Near 20-day support               price <= 20-day low * 1.03                 6
        4.17 Bullish candlestick pattern       any strong/moderate bullish pattern         8
                                                                              TOTAL =   100

    Args:
        df: DataFrame with indicator columns. Must have at least 10 rows.
        patterns: List of pattern dicts from candles.detect_patterns().

    Returns:
        Integer score clamped to [0, 100].
    """
    if len(df) < 10:
        return 0

    score = 0

    # Latest values (last row)
    last = df.iloc[-1]
    prev = df.iloc[-2]
    prev2 = df.iloc[-3] if len(df) >= 3 else prev

    # ── 4.1  RSI oversold (8 pts) ─────────────────────────────────────────
    if last.get("rsi", 50) < 35:
        score += 8

    # ── 4.2  RSI rising (4 pts) ───────────────────────────────────────────
    if len(df) >= 3 and last.get("rsi", 0) > df["rsi"].iloc[-3]:
        score += 4

    # ── 4.3  MACD above signal (4 pts) ────────────────────────────────────
    if last.get("macd_line", 0) > last.get("macd_signal", 0):
        score += 4

    # ── 4.4  MACD fresh crossover (8 pts) ─────────────────────────────────
    #   macd crossed above signal today (was below yesterday)
    macd_above_now = last.get("macd_line", 0) > last.get("macd_signal", 0)
    macd_below_prev = prev.get("macd_line", 0) <= prev.get("macd_signal", 0)
    if macd_above_now and macd_below_prev:
        score += 8

    # ── 4.5  MACD histogram expanding (4 pts) ─────────────────────────────
    if len(df) >= 3:
        h1 = last.get("macd_histogram", 0)
        h2 = prev.get("macd_histogram", 0)
        h3 = prev2.get("macd_histogram", 0)
        if h1 > h2 > h3:
            score += 4

    # ── 4.6  Bollinger %B below 0.2 (8 pts) ───────────────────────────────
    if last.get("bb_pct_b", 0.5) < 0.2:
        score += 8

    # ── 4.7  Bollinger squeeze (5 pts) ────────────────────────────────────
    #   Current bandwidth < 80% of 20-day average bandwidth
    if "bb_upper" in df.columns and "bb_lower" in df.columns:
        bandwidth = df["bb_upper"] - df["bb_lower"]
        avg_bw = bandwidth.rolling(20).mean()
        if len(avg_bw) >= 1 and avg_bw.iloc[-1] > 0:
            current_bw = bandwidth.iloc[-1]
            if current_bw < 0.80 * avg_bw.iloc[-1]:
                score += 5

    # ── 4.8  Stochastic oversold (6 pts) ──────────────────────────────────
    if last.get("stoch_k", 50) < 25:
        score += 6

    # ── 4.9  Stochastic crossover (8 pts) ─────────────────────────────────
    #   K crossed above D while both are below 70
    k_above_d_now = last.get("stoch_k", 50) > last.get("stoch_d", 50)
    k_below_d_prev = prev.get("stoch_k", 50) <= prev.get("stoch_d", 50)
    both_below_70 = last.get("stoch_k", 50) < 70 and last.get("stoch_d", 50) < 70
    if k_above_d_now and k_below_d_prev and both_below_70:
        score += 8

    # ── 4.10 EMA alignment (10 pts) ───────────────────────────────────────
    #   price > EMA20 > EMA50
    close = last.get("close", 0)
    ema20 = last.get("ema_20", 0)
    ema50 = last.get("ema_50", 0)
    if close > ema20 > ema50:
        score += 10

    # ── 4.11 EMA golden cross (7 pts) ─────────────────────────────────────
    #   EMA9 crossed above EMA20 in the last 3 days
    if "ema_9" in df.columns and "ema_20" in df.columns and len(df) >= 4:
        lookback = min(3, len(df) - 1)
        for offset in range(1, lookback + 1):
            idx_now = -offset
            idx_prev = -(offset + 1)
            if (df["ema_9"].iloc[idx_now] > df["ema_20"].iloc[idx_now] and
                    df["ema_9"].iloc[idx_prev] <= df["ema_20"].iloc[idx_prev]):
                score += 7
                break

    # ── 4.12 Volume spike (8 pts) ─────────────────────────────────────────
    if last.get("volume_ratio", 1.0) > 1.5:
        score += 8

    # ── 4.13 OBV rising (5 pts) ───────────────────────────────────────────
    #   OBV[-1] > OBV[-5] > OBV[-10]
    if "obv" in df.columns and len(df) >= 10:
        obv_1 = df["obv"].iloc[-1]
        obv_5 = df["obv"].iloc[-5]
        obv_10 = df["obv"].iloc[-10]
        if obv_1 > obv_5 > obv_10:
            score += 5

    # ── 4.14 Williams %R oversold (5 pts) ─────────────────────────────────
    if last.get("williams_r", -50) < -80:
        score += 5

    # ── 4.15 CCI oversold (5 pts) ─────────────────────────────────────────
    if last.get("cci", 0) < -100:
        score += 5

    # ── 4.16 Near 20-day support (6 pts) ──────────────────────────────────
    #   price <= 20-day low * 1.03
    if "low" in df.columns and len(df) >= 20:
        low_20d = df["low"].iloc[-20:].min()
        if close <= low_20d * 1.03:
            score += 6

    # ── 4.17 Bullish candlestick pattern (8 pts) ──────────────────────────
    #   Any strong or moderate bullish pattern detected
    if patterns:
        has_bullish = any(
            p.get("type") == "bullish" and p.get("strength") in ("strong", "moderate")
            for p in patterns
        )
        if has_bullish:
            score += 8

    # Cap at 100
    return min(score, 100)


def get_score_breakdown(df: pd.DataFrame, patterns: list[dict]) -> dict:
    """
    Return a detailed breakdown of which scoring criteria were met.

    Useful for debugging and for the AI analysis prompt.

    Args:
        df: DataFrame with indicator columns.
        patterns: List of pattern dicts from candles.detect_patterns().

    Returns:
        Dict with keys:
            - score: int (total score)
            - criteria: list of dicts with name, points, met (bool)
            - top_signals: list of criteria names that scored points
    """
    if len(df) < 10:
        return {"score": 0, "criteria": [], "top_signals": []}

    last = df.iloc[-1]
    prev = df.iloc[-2]
    prev2 = df.iloc[-3] if len(df) >= 3 else prev

    criteria = []

    def check(name, condition, points):
        met = bool(condition)
        criteria.append({"name": name, "points": points, "met": met})
        return points if met else 0

    score = 0

    score += check("RSI oversold", last.get("rsi", 50) < 35, 8)

    rsi_rising = len(df) >= 3 and last.get("rsi", 0) > df["rsi"].iloc[-3]
    score += check("RSI rising", rsi_rising, 4)

    score += check("MACD above signal",
                    last.get("macd_line", 0) > last.get("macd_signal", 0), 4)

    macd_cross = (last.get("macd_line", 0) > last.get("macd_signal", 0) and
                  prev.get("macd_line", 0) <= prev.get("macd_signal", 0))
    score += check("MACD fresh crossover", macd_cross, 8)

    hist_expanding = False
    if len(df) >= 3:
        h1, h2, h3 = (last.get("macd_histogram", 0),
                       prev.get("macd_histogram", 0),
                       prev2.get("macd_histogram", 0))
        hist_expanding = h1 > h2 > h3
    score += check("MACD histogram expanding", hist_expanding, 4)

    score += check("Bollinger %B < 0.2", last.get("bb_pct_b", 0.5) < 0.2, 8)

    bb_squeeze = False
    if "bb_upper" in df.columns and "bb_lower" in df.columns:
        bw = df["bb_upper"] - df["bb_lower"]
        avg_bw = bw.rolling(20).mean()
        if len(avg_bw) >= 1 and avg_bw.iloc[-1] > 0:
            bb_squeeze = bw.iloc[-1] < 0.80 * avg_bw.iloc[-1]
    score += check("Bollinger squeeze", bb_squeeze, 5)

    score += check("Stochastic oversold", last.get("stoch_k", 50) < 25, 6)

    stoch_cross = (last.get("stoch_k", 50) > last.get("stoch_d", 50) and
                   prev.get("stoch_k", 50) <= prev.get("stoch_d", 50) and
                   last.get("stoch_k", 50) < 70 and last.get("stoch_d", 50) < 70)
    score += check("Stochastic crossover", stoch_cross, 8)

    close = last.get("close", 0)
    ema20 = last.get("ema_20", 0)
    ema50 = last.get("ema_50", 0)
    score += check("EMA alignment", close > ema20 > ema50, 10)

    golden = False
    if "ema_9" in df.columns and "ema_20" in df.columns and len(df) >= 4:
        for offset in range(1, min(4, len(df))):
            if (df["ema_9"].iloc[-offset] > df["ema_20"].iloc[-offset] and
                    df["ema_9"].iloc[-(offset + 1)] <= df["ema_20"].iloc[-(offset + 1)]):
                golden = True
                break
    score += check("EMA golden cross", golden, 7)

    score += check("Volume spike", last.get("volume_ratio", 1.0) > 1.5, 8)

    obv_rising = False
    if "obv" in df.columns and len(df) >= 10:
        obv_rising = df["obv"].iloc[-1] > df["obv"].iloc[-5] > df["obv"].iloc[-10]
    score += check("OBV rising", obv_rising, 5)

    score += check("Williams %R oversold", last.get("williams_r", -50) < -80, 5)

    score += check("CCI oversold", last.get("cci", 0) < -100, 5)

    near_support = False
    if "low" in df.columns and len(df) >= 20:
        near_support = close <= df["low"].iloc[-20:].min() * 1.03
    score += check("Near 20-day support", near_support, 6)

    has_bullish = bool(patterns and any(
        p.get("type") == "bullish" and p.get("strength") in ("strong", "moderate")
        for p in patterns
    ))
    score += check("Bullish candlestick pattern", has_bullish, 8)

    score = min(score, 100)

    top_signals = [c["name"] for c in criteria if c["met"]]

    return {
        "score": score,
        "criteria": criteria,
        "top_signals": top_signals,
    }
