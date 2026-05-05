#!/usr/bin/env python3
"""
scanner.py — NEPSE Swing Trading Scanner
========================================
Master file that integrates downloaded data, indicators, candlesticks, and scorer.
Loads all CSVs, scores each stock, applies filters, and saves the top results.

Usage:
    python scanner.py
    python scanner.py --top 10
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from indicators import compute_indicators
from candles import detect_patterns
from scorer import score_stock, get_score_breakdown

# ── Constants ──────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data"
RESULTS_FILE = Path(__file__).parent / "scan_results.csv"

# Filters
MIN_SCORE = 55
MIN_AVG_VOLUME = 5000
ATR_MIN_PCT = 1.0
ATR_MAX_PCT = 8.0
DEFAULT_TOP_N = 5


def _log(msg: str) -> None:
    print(f"[SCAN]  {msg}")


def _load_stock(filepath: Path) -> pd.DataFrame:
    """Load a single stock CSV and return cleaned DataFrame."""
    try:
        df = pd.read_csv(filepath)
        # Handle cases where date is index or a column
        if "date" not in df.columns and df.columns[0] == "Unnamed: 0":
            df.rename(columns={"Unnamed: 0": "date"}, inplace=True)
        if "date" not in df.columns and "date" == df.index.name:
            df.reset_index(inplace=True)

        required = {"date", "open", "high", "low", "close", "volume"}
        df.columns = df.columns.str.lower().str.strip()
        if not required.issubset(set(df.columns)):
            return pd.DataFrame()

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df.dropna(subset=["open", "high", "low", "close", "volume"], inplace=True)
        df.sort_values("date", ascending=True, inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df
    except Exception:
        return pd.DataFrame()


def _passes_filters(df: pd.DataFrame, score: int) -> tuple[bool, str]:
    """Check if a stock passes all strict criteria."""
    if score < MIN_SCORE:
        return False, f"Score {score} < {MIN_SCORE}"

    avg_vol = df["volume"].tail(20).mean()
    if avg_vol < MIN_AVG_VOLUME:
        return False, f"Avg volume {avg_vol:.0f} < {MIN_AVG_VOLUME}"

    last = df.iloc[-1]
    atr = last.get("atr", 0)
    close = last.get("close", 1)
    
    if close > 0:
        atr_pct = (atr / close) * 100
        if atr_pct < ATR_MIN_PCT:
            return False, f"ATR {atr_pct:.1f}% < {ATR_MIN_PCT}% (too flat)"
        if atr_pct > ATR_MAX_PCT:
            return False, f"ATR {atr_pct:.1f}% > {ATR_MAX_PCT}% (too volatile)"

    return True, "Passed"


def scan(top_n: int = DEFAULT_TOP_N, use_ai: bool = True) -> None:
    """Run the scanning pipeline."""
    if not DATA_DIR.exists() or not list(DATA_DIR.glob("*.csv")):
        print("ERROR: No data found. Run downloader.py first:")
        print("  python downloader.py")
        sys.exit(1)

    csv_files = sorted(DATA_DIR.glob("*.csv"))
    _log(f"Found {len(csv_files)} stock files in {DATA_DIR}")

    # ── Step 1 & 2 & 3 & 4: Load, Indicators, Patterns, Score ─────────────
    _log("Computing indicators, patterns, and scores...")
    all_results = []
    skipped = 0

    for filepath in csv_files:
        symbol = filepath.stem.upper()
        df = _load_stock(filepath)

        if df.empty or len(df) < 60:
            skipped += 1
            continue

        try:
            # 2. Compute indicators
            df_ind = compute_indicators(df)
            if df_ind.empty or len(df_ind) < 10:
                skipped += 1
                continue

            # 3. Detect patterns
            patterns = detect_patterns(df_ind)
            
            # 4. Score each stock
            score = score_stock(df_ind, patterns)
            breakdown = get_score_breakdown(df_ind, patterns)

            # Store preliminary results
            all_results.append({
                "symbol": symbol,
                "score": score,
                "price": df_ind["close"].iloc[-1],
                "df": df_ind,
                "patterns": patterns,
                "breakdown": breakdown
            })
        except Exception as e:
            _log(f"Error processing {symbol}: {e}")
            skipped += 1

    _log(f"Successfully processed {len(all_results)} stocks, skipped {skipped}")

    if not all_results:
        _log("No stocks scored. Check your data files.")
        return

    # ── Step 5: Apply Filters ──────────────────────────────────────────────
    _log("Applying strict trading filters...")
    filtered_results = []
    
    for r in all_results:
        passed, reason = _passes_filters(r["df"], r["score"])
        r["filter_status"] = "Passed" if passed else reason
        
        if passed:
            filtered_results.append(r)

    _log(f"{len(filtered_results)} stocks passed all filters.")

    # ── Step 6: Sort by Score ──────────────────────────────────────────────
    filtered_results.sort(key=lambda x: x["score"], reverse=True)
    all_results.sort(key=lambda x: x["score"], reverse=True)

    # ── Step 7: Select Top N ───────────────────────────────────────────────
    top_candidates = filtered_results[:top_n]
    
    # ── Step 8: AI Analysis ────────────────────────────────────────────────
    if use_ai and top_candidates:
        _log(f"Sending top {len(top_candidates)} candidates to Gemini AI...")
        try:
            import ai
            import time
            for i, cand in enumerate(top_candidates):
                _log(f"  Analyzing {cand['symbol']}...")
                ai_res = ai.analyze_stock(
                    symbol=cand["symbol"],
                    df=cand["df"],
                    patterns=cand["patterns"],
                    score=cand["score"],
                    breakdown=cand["breakdown"]
                )
                cand["ai"] = ai_res
                if i < len(top_candidates) - 1:
                    time.sleep(0.5)
        except ImportError as e:
            _log(f"Could not load AI module: {e}")
    
    # Save all scores to CSV (for record keeping)
    csv_rows = []
    for r in all_results:
        row = {
            "Symbol": r["symbol"], 
            "Score": r["score"],
            "Price": round(r["price"], 2), 
            "Filter_Status": r["filter_status"]
        }
        if "ai" in r:
            row["AI_Rec"] = r["ai"].get("recommendation", "ERROR")
            row["AI_Setup"] = r["ai"].get("setup_name", "")
            row["AI_Entry"] = r["ai"].get("entry_low", "")
            row["AI_Target"] = r["ai"].get("target_1", "")
        csv_rows.append(row)

    results_df = pd.DataFrame(csv_rows)
    results_df.to_csv(RESULTS_FILE, index=False)
    _log(f"Saved all {len(all_results)} scanned stocks to {RESULTS_FILE}")

    # Print Output
    print("\n" + "=" * 80)
    print(f"  TOP {len(top_candidates)} SWING TRADE CANDIDATES")
    print("=" * 80)
    
    if not top_candidates:
        print("No stocks passed all filters to make the top list.")
    else:
        print(f"{'Rank':>4}  {'Symbol':<10} {'Score':>5}  {'Price':>8}  {'AI Rec':<8}  {'Setup'}")
        print("-" * 80)
        for i, r in enumerate(top_candidates, 1):
            ai_str = r.get("ai", {}).get("recommendation", "N/A")
            setup_str = r.get("ai", {}).get("setup_name", "")[:30]
            print(f"{i:>4}  {r['symbol']:<10} {r['score']:>5}  NPR {r['price']:>6.2f}  {ai_str:<8}  {setup_str}")
    
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="NEPSE Swing Trading Scanner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--top", type=int, default=DEFAULT_TOP_N,
                        help=f"Number of top stocks to output (default: {DEFAULT_TOP_N})")
    parser.add_argument("--no-ai", action="store_true",
                        help="Skip Gemini AI analysis")

    args = parser.parse_args()
    scan(top_n=args.top, use_ai=not args.no_ai)


if __name__ == "__main__":
    main()
