"""
ai.py — Gemini AI Analysis Module
====================================
Sends top-scored stocks to Gemini 2.0 Flash for structured swing trade analysis.
Returns clean JSON with entry/exit levels, risk/reward, and recommendation.

Usage:
    from ai import analyze_stock
    result = analyze_stock(symbol, df, patterns, score, breakdown)

API Key:
    Set GEMINI_API_KEY below or via environment variable GEMINI_API_KEY.
"""

import json
import os
import time

# ══════════════════════════════════════════════════════════════════════════════
#  ADD YOUR GEMINI API KEY HERE AND ONLY HERE
# ══════════════════════════════════════════════════════════════════════════════
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyCV_V7q4dFUHuKnDos5lTp1FG7Ar1ZUE7M")


# ── System Prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are an expert NEPSE swing trader and technical analyst with 15 years "
    "of experience. You receive pre-scored stocks with computed technical "
    "indicators. NEPSE context: 5% daily circuit breaker limit, T+3 settlement, "
    "lower liquidity than international markets. Analyze all indicators "
    "holistically — never in isolation. Return ONLY valid JSON. No markdown. "
    "No explanation. No extra text. If unsure, set confidence to Low rather "
    "than fabricating data."
)


def _build_user_prompt(symbol: str, df, patterns: list[dict],
                       score: int, breakdown: dict) -> str:
    """Build the per-stock user prompt with all indicator values."""
    last = df.iloc[-1]

    # RSI
    rsi_val = last.get("rsi", 50)
    rsi_zone = "oversold" if rsi_val < 30 else ("overbought" if rsi_val > 70 else "neutral")
    rsi_rising = "Yes" if (len(df) >= 3 and rsi_val > df["rsi"].iloc[-3]) else "No"

    # MACD
    macd_above = "Yes" if last.get("macd_line", 0) > last.get("macd_signal", 0) else "No"
    macd_cross = "No"
    if len(df) >= 2:
        prev = df.iloc[-2]
        if (last.get("macd_line", 0) > last.get("macd_signal", 0) and
                prev.get("macd_line", 0) <= prev.get("macd_signal", 0)):
            macd_cross = "Yes"

    # Bollinger
    pct_b = last.get("bb_pct_b", 0.5)
    if pct_b < 0.2:
        bb_pos = "near lower band"
    elif pct_b > 0.8:
        bb_pos = "near upper band"
    else:
        bb_pos = "mid-band"

    bb_squeeze = "No"
    if "bb_upper" in df.columns and "bb_lower" in df.columns:
        bw = df["bb_upper"] - df["bb_lower"]
        avg_bw = bw.rolling(20).mean()
        if len(avg_bw) >= 1 and avg_bw.iloc[-1] > 0:
            if bw.iloc[-1] < 0.80 * avg_bw.iloc[-1]:
                bb_squeeze = "Yes"

    # Stochastic
    stoch_k = last.get("stoch_k", 50)
    stoch_zone = "oversold" if stoch_k < 20 else ("overbought" if stoch_k > 80 else "neutral")
    stoch_cross = "No"
    if len(df) >= 2:
        prev = df.iloc[-2]
        if (last.get("stoch_k", 50) > last.get("stoch_d", 50) and
                prev.get("stoch_k", 50) <= prev.get("stoch_d", 50)):
            stoch_cross = "Yes"

    # EMA
    close_val = last.get("close", 0)
    ema20 = last.get("ema_20", 0)
    ema50 = last.get("ema_50", 0)
    ema_aligned = "Yes" if close_val > ema20 > ema50 else "No"

    golden_cross = "No"
    if "ema_9" in df.columns and "ema_20" in df.columns and len(df) >= 4:
        for offset in range(1, min(4, len(df))):
            if (df["ema_9"].iloc[-offset] > df["ema_20"].iloc[-offset] and
                    df["ema_9"].iloc[-(offset + 1)] <= df["ema_20"].iloc[-(offset + 1)]):
                golden_cross = "Yes"
                break

    # OBV
    obv_rising = "No"
    if "obv" in df.columns and len(df) >= 10:
        if df["obv"].iloc[-1] > df["obv"].iloc[-5] > df["obv"].iloc[-10]:
            obv_rising = "Yes"

    # Volume
    vol_ratio = last.get("volume_ratio", 1.0)
    vol_spike = "Yes" if vol_ratio > 1.5 else "No"

    # Williams %R
    wr_val = last.get("williams_r", -50)
    wr_zone = "oversold" if wr_val < -80 else ("overbought" if wr_val > -20 else "neutral")

    # CCI
    cci_val = last.get("cci", 0)
    cci_zone = "oversold" if cci_val < -100 else ("overbought" if cci_val > 100 else "neutral")

    # ATR
    atr_val = last.get("atr", 0)
    atr_pct = (atr_val / close_val * 100) if close_val > 0 else 0

    # Support / Resistance
    support = df["low"].iloc[-20:].min() if len(df) >= 20 else df["low"].min()
    resistance = df["high"].iloc[-20:].max() if len(df) >= 20 else df["high"].max()
    near_support = "Yes" if close_val <= support * 1.03 else "No"
    near_resistance = "Yes" if close_val >= resistance * 0.97 else "No"

    # Returns
    ret_5d = 0
    ret_20d = 0
    if len(df) >= 6:
        ret_5d = round((close_val / df["close"].iloc[-6] - 1) * 100, 2)
    if len(df) >= 21:
        ret_20d = round((close_val / df["close"].iloc[-21] - 1) * 100, 2)

    # Patterns
    pattern_list = ", ".join(
        f"{p['name']} ({p['strength']})" for p in patterns
        if p.get("type") == "bullish"
    ) or "None"

    prompt = (
        f"Analyze NEPSE stock {symbol} for swing trading.\n"
        f"Score: {score}/100  |  Price: NPR {close_val:.2f}\n"
        f"RSI: {rsi_val:.1f} ({rsi_zone})  |  RSI rising: {rsi_rising}\n"
        f"MACD crossover: {macd_cross}  |  Above signal: {macd_above}\n"
        f"Bollinger %B: {pct_b:.2f}  |  Position: {bb_pos}  |  Squeeze: {bb_squeeze}\n"
        f"Stochastic K: {stoch_k:.1f}  |  Zone: {stoch_zone}  |  Crossover: {stoch_cross}\n"
        f"EMA aligned (price>EMA20>EMA50): {ema_aligned}\n"
        f"EMA golden cross: {golden_cross}\n"
        f"OBV rising: {obv_rising}\n"
        f"Volume ratio: {vol_ratio:.2f}x avg  |  Spike: {vol_spike}\n"
        f"Williams %R: {wr_val:.1f} ({wr_zone})\n"
        f"CCI: {cci_val:.1f} ({cci_zone})\n"
        f"ATR: {atr_pct:.2f}% of price\n"
        f"Support: NPR {support:.2f}  |  Resistance: NPR {resistance:.2f}\n"
        f"Near support: {near_support}  |  Near resistance: {near_resistance}\n"
        f"5-day return: {ret_5d}%  |  20-day return: {ret_20d}%\n"
        f"Candlestick patterns: {pattern_list}\n\n"
        f'Return this exact JSON and nothing else:\n'
        f'{{\n'
        f'  "recommendation": "BUY or HOLD or AVOID",\n'
        f'  "confidence": "High or Medium or Low",\n'
        f'  "entry_low": number,\n'
        f'  "entry_high": number,\n'
        f'  "stop_loss": number,\n'
        f'  "target_1": number,\n'
        f'  "target_2": number,\n'
        f'  "risk_reward_ratio": number,\n'
        f'  "holding_period": "3-5 days or 1-2 weeks or 2-3 weeks",\n'
        f'  "setup_name": "short name e.g. Oversold Bounce",\n'
        f'  "key_reason": "one sentence",\n'
        f'  "main_risk": "one sentence"\n'
        f'}}'
    )
    return prompt


def _parse_gemini_response(raw: str) -> dict:
    """Strip markdown fences and parse JSON from Gemini response."""
    text = raw.strip()

    # Strip markdown code fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    if text.startswith("json"):
        text = text[4:].strip()

    return json.loads(text)


def analyze_stock(symbol: str, df, patterns: list[dict],
                  score: int, breakdown: dict,
                  max_retries: int = 1) -> dict:
    """
    Send a single stock to Gemini 2.0 Flash for swing trade analysis.

    Args:
        symbol: Stock ticker symbol.
        df: DataFrame with indicator columns.
        patterns: List of pattern dicts from candles.py.
        score: Integer score from scorer.py.
        breakdown: Score breakdown dict from scorer.get_score_breakdown().
        max_retries: Number of retries on JSON parse failure.

    Returns:
        Dict with Gemini's structured analysis, or error dict on failure.
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return {
            "error": "google-genai not installed. Run: pip install google-genai",
            "symbol": symbol,
        }

    if GEMINI_API_KEY.startswith("AIza_PASTE"):
        return {
            "error": "No API key set. Add your key to ai.py or set GEMINI_API_KEY env var.",
            "symbol": symbol,
        }

    client = genai.Client(api_key=GEMINI_API_KEY)
    user_prompt = _build_user_prompt(symbol, df, patterns, score, breakdown)

    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.2,
                    max_output_tokens=600,
                    response_mime_type="application/json",
                ),
                contents=user_prompt,
            )

            result = _parse_gemini_response(response.text)
            result["symbol"] = symbol
            result["score"] = score
            return result

        except json.JSONDecodeError:
            if attempt < max_retries:
                time.sleep(1)
                continue
            return {
                "error": "Gemini returned invalid JSON after retries",
                "raw_response": response.text[:500] if response else "",
                "symbol": symbol,
            }
        except Exception as e:
            return {
                "error": str(e),
                "symbol": symbol,
            }

    return {"error": "Max retries exceeded", "symbol": symbol}


def analyze_batch(stocks: list[dict], delay: float = 0.5) -> list[dict]:
    """
    Analyze multiple stocks sequentially with rate limiting.

    Args:
        stocks: List of dicts, each with keys:
            symbol, df, patterns, score, breakdown
        delay: Seconds to wait between API calls.

    Returns:
        List of Gemini analysis result dicts.
    """
    results = []
    for i, stock in enumerate(stocks):
        result = analyze_stock(
            symbol=stock["symbol"],
            df=stock["df"],
            patterns=stock["patterns"],
            score=stock["score"],
            breakdown=stock["breakdown"],
        )
        results.append(result)

        # Rate limit between calls (skip delay on last item)
        if i < len(stocks) - 1:
            time.sleep(delay)

    return results
