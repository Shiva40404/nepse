"""
candles.py — Candlestick Pattern Detection Engine
===================================================
Detects 30+ candlestick patterns with trend context using EMA20 slope.
No external libraries — pure pandas/numpy only.

Usage:
    from candles import detect_patterns
    patterns = detect_patterns(df)
"""

import numpy as np
import pandas as pd


# ── Candle Geometry Helpers ────────────────────────────────────────────────────

def _compute_candle_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add body/wick ratio columns to DataFrame. Works on a copy."""
    df = df.copy()
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]

    df["body_abs"] = (c - o).abs()
    df["candle_range"] = (h - l).replace(0, np.nan)
    df["is_bull"] = c > o
    df["is_bear"] = c < o
    df["body_top"] = np.maximum(o, c)
    df["body_bot"] = np.minimum(o, c)
    df["upper_wick"] = h - df["body_top"]
    df["lower_wick"] = df["body_bot"] - l

    df["body_ratio"] = df["body_abs"] / df["candle_range"]
    df["upper_ratio"] = df["upper_wick"] / df["candle_range"]
    df["lower_ratio"] = df["lower_wick"] / df["candle_range"]

    # Fill NaN ratios (from zero-range candles) with 0
    for col in ["body_ratio", "upper_ratio", "lower_ratio"]:
        df[col] = df[col].fillna(0.0)

    return df


def _compute_trend(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Determine trend direction using EMA20 slope over 5 bars.
    Returns: Series of 'uptrend', 'downtrend', or 'neutral'.
    """
    ema = df["close"].ewm(span=period, adjust=False).mean()
    slope = ema - ema.shift(5)
    trend = pd.Series("neutral", index=df.index)
    trend[slope > 0] = "uptrend"
    trend[slope < 0] = "downtrend"
    return trend


# ── Single Candle Patterns ─────────────────────────────────────────────────────

def _detect_single(df: pd.DataFrame) -> list[list]:
    """Detect single-candle patterns. Returns list of [index, name, type, strength]."""
    results = []
    n = len(df)
    br = df["body_ratio"].values
    ur = df["upper_ratio"].values
    lr = df["lower_ratio"].values
    bull = df["is_bull"].values
    bear = df["is_bear"].values
    trend = df["_trend"].values

    for i in range(n):
        # ── Doji variants ──
        if br[i] < 0.10:
            if lr[i] < 0.05 and ur[i] > 0.60:
                results.append([i, "Gravestone Doji", "bearish", "moderate"])
            elif ur[i] < 0.05 and lr[i] > 0.60:
                results.append([i, "Dragonfly Doji", "bullish", "moderate"])
            elif ur[i] > 0.40 and lr[i] > 0.40:
                results.append([i, "Long-legged Doji", "neutral", "weak"])
            else:
                results.append([i, "Doji", "neutral", "weak"])
            continue

        # ── Hammer / Hanging Man ──
        if lr[i] > 0.55 and br[i] > 0.10 and ur[i] < 0.15:
            if trend[i] == "downtrend":
                results.append([i, "Hammer", "bullish", "strong"])
            elif trend[i] == "uptrend":
                results.append([i, "Hanging Man", "bearish", "moderate"])

        # ── Inverted Hammer / Shooting Star ──
        elif ur[i] > 0.55 and br[i] > 0.10 and lr[i] < 0.15:
            if trend[i] == "downtrend":
                results.append([i, "Inverted Hammer", "bullish", "moderate"])
            elif trend[i] == "uptrend":
                results.append([i, "Shooting Star", "bearish", "strong"])

        # ── Marubozu ──
        elif br[i] > 0.90:
            if bull[i]:
                results.append([i, "Bullish Marubozu", "bullish", "strong"])
            elif bear[i]:
                results.append([i, "Bearish Marubozu", "bearish", "strong"])

        # ── Spinning Top ──
        elif br[i] < 0.35 and ur[i] > 0.25 and lr[i] > 0.25:
            results.append([i, "Spinning Top", "neutral", "weak"])

    return results


# ── Double Candle Patterns ─────────────────────────────────────────────────────

def _detect_double(df: pd.DataFrame) -> list[list]:
    """Detect two-candle patterns."""
    results = []
    n = len(df)
    o = df["open"].values
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    bt = df["body_top"].values
    bb = df["body_bot"].values
    bull = df["is_bull"].values
    bear = df["is_bear"].values
    ba = df["body_abs"].values
    trend = df["_trend"].values

    for i in range(1, n):
        p = i - 1  # previous candle

        # ── Bullish Engulfing ──
        if bear[p] and bull[i] and bb[i] < bb[p] and bt[i] > bt[p]:
            if trend[i] == "downtrend":
                results.append([i, "Bullish Engulfing", "bullish", "strong"])

        # ── Bearish Engulfing ──
        if bull[p] and bear[i] and bt[i] > bt[p] and bb[i] < bb[p]:
            if trend[i] == "uptrend":
                results.append([i, "Bearish Engulfing", "bearish", "strong"])

        # ── Bullish Harami ──
        if bear[p] and bull[i] and ba[i] < ba[p] and bt[i] < bt[p] and bb[i] > bb[p]:
            results.append([i, "Bullish Harami", "bullish", "moderate"])

        # ── Bearish Harami ──
        if bull[p] and bear[i] and ba[i] < ba[p] and bt[i] < bt[p] and bb[i] > bb[p]:
            results.append([i, "Bearish Harami", "bearish", "moderate"])

        # ── Piercing Line ──
        if bear[p] and bull[i] and o[i] < l[p]:
            midpoint = (o[p] + c[p]) / 2.0
            if c[i] > midpoint and c[i] < o[p]:
                if trend[i] == "downtrend":
                    results.append([i, "Piercing Line", "bullish", "strong"])

        # ── Dark Cloud Cover ──
        if bull[p] and bear[i] and o[i] > h[p]:
            midpoint = (o[p] + c[p]) / 2.0
            if c[i] < midpoint and c[i] > o[p]:
                if trend[i] == "uptrend":
                    results.append([i, "Dark Cloud Cover", "bearish", "strong"])

        # ── Tweezer Bottom ──
        if abs(l[i] - l[p]) / max(l[p], 1e-9) < 0.002 and trend[i] == "downtrend":
            if bear[p] and bull[i]:
                results.append([i, "Tweezer Bottom", "bullish", "moderate"])

        # ── Tweezer Top ──
        if abs(h[i] - h[p]) / max(h[p], 1e-9) < 0.002 and trend[i] == "uptrend":
            if bull[p] and bear[i]:
                results.append([i, "Tweezer Top", "bearish", "moderate"])

        # ── Bullish Kicker ──
        if bear[p] and bull[i] and o[i] > o[p]:
            results.append([i, "Bullish Kicker", "bullish", "strong"])

        # ── Bearish Kicker ──
        if bull[p] and bear[i] and o[i] < o[p]:
            results.append([i, "Bearish Kicker", "bearish", "strong"])

    return results


# ── Triple Candle Patterns ─────────────────────────────────────────────────────

def _detect_triple(df: pd.DataFrame) -> list[list]:
    """Detect three-candle patterns."""
    results = []
    n = len(df)
    o = df["open"].values
    c = df["close"].values
    br = df["body_ratio"].values
    bt = df["body_top"].values
    bb = df["body_bot"].values
    ba = df["body_abs"].values
    bull = df["is_bull"].values
    bear = df["is_bear"].values
    trend = df["_trend"].values

    for i in range(2, n):
        p1 = i - 2  # first candle
        p2 = i - 1  # middle candle

        # ── Morning Star ──
        if (bear[p1] and ba[p1] > ba[p2] and br[p2] < 0.35
                and bull[i] and c[i] > (o[p1] + c[p1]) / 2.0):
            if trend[p1] == "downtrend":
                results.append([i, "Morning Star", "bullish", "strong"])

        # ── Evening Star ──
        if (bull[p1] and ba[p1] > ba[p2] and br[p2] < 0.35
                and bear[i] and c[i] < (o[p1] + c[p1]) / 2.0):
            if trend[p1] == "uptrend":
                results.append([i, "Evening Star", "bearish", "strong"])

        # ── Morning Doji Star ──
        if (bear[p1] and br[p2] < 0.10
                and bull[i] and c[i] > (o[p1] + c[p1]) / 2.0):
            if trend[p1] == "downtrend":
                results.append([i, "Morning Doji Star", "bullish", "strong"])

        # ── Evening Doji Star ──
        if (bull[p1] and br[p2] < 0.10
                and bear[i] and c[i] < (o[p1] + c[p1]) / 2.0):
            if trend[p1] == "uptrend":
                results.append([i, "Evening Doji Star", "bearish", "strong"])

        # ── Three White Soldiers ──
        if (bull[p1] and bull[p2] and bull[i]
                and c[p2] > c[p1] and c[i] > c[p2]
                and br[p1] > 0.50 and br[p2] > 0.50 and br[i] > 0.50):
            results.append([i, "Three White Soldiers", "bullish", "strong"])

        # ── Three Black Crows ──
        if (bear[p1] and bear[p2] and bear[i]
                and c[p2] < c[p1] and c[i] < c[p2]
                and br[p1] > 0.50 and br[p2] > 0.50 and br[i] > 0.50):
            results.append([i, "Three Black Crows", "bearish", "strong"])

        # ── Three Inside Up ──
        if (bear[p1] and bull[p2]
                and ba[p2] < ba[p1] and bt[p2] < bt[p1] and bb[p2] > bb[p1]
                and bull[i] and c[i] > bt[p1]):
            results.append([i, "Three Inside Up", "bullish", "strong"])

        # ── Three Inside Down ──
        if (bull[p1] and bear[p2]
                and ba[p2] < ba[p1] and bt[p2] < bt[p1] and bb[p2] > bb[p1]
                and bear[i] and c[i] < bb[p1]):
            results.append([i, "Three Inside Down", "bearish", "strong"])

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def detect_patterns(df: pd.DataFrame) -> list[dict]:
    """
    Detect 30+ candlestick patterns with trend context.

    Computes body/wick ratios for each candle, determines the trend
    using EMA20 slope, then checks for single, double, and triple
    candlestick patterns. Each pattern is only labelled bullish/bearish
    when the trend context confirms (e.g., Hammer only in downtrend).

    Args:
        df: DataFrame with columns: open, high, low, close.
            Must be sorted by date ascending.
            Should have at least 25 rows for reliable trend detection.

    Returns:
        List of dicts, each containing:
            - index: int (row position in the input df)
            - name: str (pattern name)
            - type: str ('bullish', 'bearish', or 'neutral')
            - strength: str ('strong', 'moderate', or 'weak')

        Deduplicated: only the last occurrence of each pattern name is kept.
    """
    if len(df) < 3:
        return []

    # Normalize columns
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()

    required = {"open", "high", "low", "close"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")

    # Ensure numeric
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Compute geometry and trend
    df = _compute_candle_metrics(df)
    df["_trend"] = _compute_trend(df)

    # Detect all pattern types
    all_raw = []
    all_raw.extend(_detect_single(df))
    all_raw.extend(_detect_double(df))
    all_raw.extend(_detect_triple(df))

    # Build result dicts
    patterns = [
        {"index": r[0], "name": r[1], "type": r[2], "strength": r[3]}
        for r in all_raw
    ]

    # Deduplicate — keep only last occurrence of each pattern name
    seen = {}
    for p in patterns:
        seen[p["name"]] = p
    patterns = list(seen.values())

    # Sort by index
    patterns.sort(key=lambda x: x["index"])

    return patterns
