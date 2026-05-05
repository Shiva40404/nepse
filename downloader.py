#!/usr/bin/env python3
"""
downloader.py — NEPSE Stock Data Downloader
============================================
Fetches historical OHLCV data for all NEPSE listed companies using
NepseUnofficialApi and saves each stock as a CSV in the data/ folder.

Usage:
    python downloader.py                  # Full download of all stocks
    python downloader.py --update         # Append today's data only
    python downloader.py --symbol NABIL   # Download single stock only

Requirements:
    pip install git+https://github.com/basic-bgnr/NepseUnofficialApi
    pip install pandas
"""

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

# ── Constants ──────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data"
MIN_CANDLES = 60          # Skip stocks with fewer candles than this
RATE_LIMIT_SECONDS = 0.5  # Delay between API calls to avoid IP blocking
HISTORY_YEARS = 5         # How many years of history to fetch on full download
OHLCV_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


# ── Logging Helpers ────────────────────────────────────────────────────────────
def _log_info(msg: str) -> None:
    """Print info-level log to stdout."""
    print(f"[INFO]  {msg}")


def _log_warn(msg: str) -> None:
    """Print warning-level log to stderr."""
    print(f"[WARN]  {msg}", file=sys.stderr)


def _log_error(msg: str) -> None:
    """Print error-level log to stderr."""
    print(f"[ERROR] {msg}", file=sys.stderr)


def _log_skip(symbol: str, reason: str) -> None:
    """Log a skipped symbol with reason."""
    print(f"[SKIP]  {symbol}: {reason}")


# ── NEPSE Client Initialization ───────────────────────────────────────────────
def _init_nepse():
    """
    Initialize and return a Nepse client instance.
    Sets TLS verification to False (required due to NEPSE's incomplete
    SSL certificate chain).
    """
    try:
        from nepse import Nepse
    except ImportError:
        _log_error(
            "NepseUnofficialApi not installed.\n"
            "Install with: pip install git+https://github.com/basic-bgnr/NepseUnofficialApi"
        )
        sys.exit(1)

    nepse_client = Nepse()
    nepse_client.setTLSVerification(False)
    return nepse_client


# ── Data Fetching Functions ────────────────────────────────────────────────────
def fetch_company_list(nepse_client) -> list[dict]:
    """
    Fetch the full list of listed companies from NEPSE.

    Returns:
        List of dicts, each containing at minimum 'symbol' and 'id' keys.
    """
    _log_info("Fetching company list from NEPSE...")
    try:
        companies = nepse_client.getCompanyList()
        _log_info(f"Found {len(companies)} listed companies.")
        return companies
    except Exception as e:
        _log_error(f"Failed to fetch company list: {e}")
        return []


def fetch_price_history(nepse_client, symbol: str,
                        start_date: date = None,
                        end_date: date = None,
                        history_years: int = HISTORY_YEARS) -> pd.DataFrame:
    """
    Fetch historical OHLCV price-volume data for a single stock.

    The NepseUnofficialApi's getCompanyPriceVolumeHistory method returns
    paginated data. The API's default pagination limit is 500 records.
    For stocks with longer histories, we fetch in yearly chunks to ensure
    complete coverage.

    Args:
        nepse_client: Initialized Nepse client instance.
        symbol: Stock ticker symbol (e.g. 'NABIL').
        start_date: Start date for history fetch. Defaults to HISTORY_YEARS ago.
        end_date: End date for history fetch. Defaults to today.

    Returns:
        DataFrame with columns: date, open, high, low, close, volume
        Empty DataFrame if fetch fails or stock has no data.
    """
    if end_date is None:
        end_date = date.today()
    if start_date is None:
        start_date = end_date - timedelta(days=365 * history_years)

    symbol = symbol.upper().strip()

    all_records = []

    # Fetch in yearly chunks to handle the 500-record pagination limit
    chunk_start = start_date
    while chunk_start < end_date:
        chunk_end = min(chunk_start + timedelta(days=365), end_date)

        try:
            response = nepse_client.getCompanyPriceVolumeHistory(
                symbol=symbol,
                start_date=chunk_start,
                end_date=chunk_end,
            )

            # The sync Nepse client returns the full JSON response.
            # The data lives under the 'content' key for paginated endpoints.
            if isinstance(response, dict) and "content" in response:
                records = response["content"]
            elif isinstance(response, list):
                records = response
            else:
                records = []

            if records:
                all_records.extend(records)

        except KeyError:
            # Symbol not found in security ID keymap — likely delisted or promoter share
            _log_skip(symbol, "Symbol not found in NEPSE security list (possibly delisted)")
            return pd.DataFrame(columns=OHLCV_COLUMNS)
        except Exception as e:
            _log_warn(f"{symbol}: Failed to fetch chunk {chunk_start} → {chunk_end}: {e}")

        chunk_start = chunk_end + timedelta(days=1)
        time.sleep(RATE_LIMIT_SECONDS)

    if not all_records:
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    return _normalize_dataframe(all_records, symbol)


def _normalize_dataframe(records: list[dict], symbol: str) -> pd.DataFrame:
    """
    Convert raw API response records into a clean, normalized DataFrame.

    Handles column name normalization, type conversion, deduplication,
    and date sorting. The API returns records with varying field names
    depending on the endpoint version.

    Args:
        records: List of dicts from the NEPSE API response.
        symbol: Stock symbol for logging purposes.

    Returns:
        Cleaned DataFrame with columns: date, open, high, low, close, volume
    """
    df = pd.DataFrame(records)

    # Normalize column names to lowercase
    df.columns = df.columns.str.lower().str.strip()

    # Map known column name variants to our standard names
    column_mapping = {
        # Date variants
        "businessdate": "date",
        "business_date": "date",
        "tradeddate": "date",
        "traded_date": "date",
        # OHLCV variants
        "openprice": "open",
        "open_price": "open",
        "highprice": "high",
        "high_price": "high",
        "maxprice": "high",
        "lowprice": "low",
        "low_price": "low",
        "minprice": "low",
        "closeprice": "close",
        "close_price": "close",
        "closingprice": "close",
        "lastprice": "close",
        "lasttradedprice": "close",
        "totaltradedsharesquantity": "volume",
        "totaltradedsharequantity": "volume",
        "tradedshares": "volume",
        "totalquantity": "volume",
        "sharestraded": "volume",
        "totalquanity": "volume",  # typo in some API responses
        "totaltradedquantity": "volume",  # NEPSE API variant
    }

    df.rename(columns=column_mapping, inplace=True)

    # Ensure all required columns exist (except 'open' which can be estimated)
    required_cols = set(OHLCV_COLUMNS) - {'open'}
    for col in required_cols:
        if col not in df.columns:
            _log_warn(f"{symbol}: Missing column '{col}' — available: {list(df.columns)}")
            return pd.DataFrame(columns=OHLCV_COLUMNS)

    # If 'open' is missing, estimate it as the average of high and low
    if 'open' not in df.columns:
        _log_warn(f"{symbol}: Missing 'open' column — estimating from high/low average")
        df['open'] = (df['high'] + df['low']) / 2

    # Keep only the standard OHLCV columns
    df = df[OHLCV_COLUMNS].copy()

    # Convert date column — handle both timestamp and string formats
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df.dropna(subset=["date"], inplace=True)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    # Convert numeric columns safely — never use fillna(0), drop NaN instead
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(subset=["open", "high", "low", "close", "volume"], inplace=True)

    # Volume must be integer
    df["volume"] = df["volume"].astype(int)

    # Remove duplicates and sort by date ascending
    df.drop_duplicates(subset=["date"], keep="last", inplace=True)
    df.sort_values("date", ascending=True, inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df


def fetch_live_market(nepse_client) -> list[dict]:
    """
    Fetch today's live market data for all stocks.
    Used for the --update flow to append today's row.

    Returns:
        List of dicts with today's price data for each stock.
    """
    _log_info("Fetching today's live market data...")
    try:
        data = nepse_client.getLiveMarket()
        if isinstance(data, list):
            _log_info(f"Received live data for {len(data)} securities.")
            return data
        elif isinstance(data, dict) and "content" in data:
            _log_info(f"Received live data for {len(data['content'])} securities.")
            return data["content"]
        else:
            _log_warn("Unexpected live market response format.")
            return []
    except Exception as e:
        _log_error(f"Failed to fetch live market data: {e}")
        return []


# ── Save & Update Functions ────────────────────────────────────────────────────
def save_stock_csv(df: pd.DataFrame, symbol: str) -> None:
    """
    Save a stock's OHLCV DataFrame to CSV in the data/ directory.

    The CSV is saved with the date as the index column.

    Args:
        df: DataFrame with columns: date, open, high, low, close, volume
        symbol: Stock ticker symbol used as the filename.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    filepath = DATA_DIR / f"{symbol.upper()}.csv"

    # Set date as index before saving
    df_save = df.copy()
    df_save.set_index("date", inplace=True)
    df_save.to_csv(filepath)


def load_stock_csv(symbol: str) -> pd.DataFrame:
    """
    Load an existing stock CSV from the data/ directory.

    Returns:
        DataFrame with date as a regular column, or empty DataFrame if not found.
    """
    filepath = DATA_DIR / f"{symbol.upper()}.csv"
    if not filepath.exists():
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    try:
        df = pd.read_csv(filepath)

        # If date was saved as index, it becomes the first column on reload
        if "date" not in df.columns and df.index.name == "date":
            df.reset_index(inplace=True)

        # Ensure columns exist
        for col in OHLCV_COLUMNS:
            if col not in df.columns:
                return pd.DataFrame(columns=OHLCV_COLUMNS)

        # Convert types safely
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        for col in ["open", "high", "low", "close"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").astype("Int64")
        df.dropna(subset=OHLCV_COLUMNS, inplace=True)
        df["volume"] = df["volume"].astype(int)

        df.sort_values("date", ascending=True, inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    except Exception as e:
        _log_warn(f"Failed to load {filepath}: {e}")
        return pd.DataFrame(columns=OHLCV_COLUMNS)


# ── Main Workflow Functions ────────────────────────────────────────────────────
def download_all(nepse_client, single_symbol: str = None, history_years: int = HISTORY_YEARS) -> None:
    """
    Full download: fetch historical data for all stocks (or a single symbol).

    Steps:
        1. Fetch company list from NEPSE
        2. For each company, fetch full price-volume history
        3. Skip stocks with < MIN_CANDLES rows
        4. Save to data/SYMBOL.csv

    Args:
        nepse_client: Initialized Nepse client.
        single_symbol: If provided, only download this one stock.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if single_symbol:
        symbols = [single_symbol.upper().strip()]
        _log_info(f"Single stock download mode: {symbols[0]}")
    else:
        companies = fetch_company_list(nepse_client)
        if not companies:
            _log_error("No companies found. Aborting download.")
            return
        symbols = [c.get("symbol", "").upper().strip() for c in companies]
        symbols = [s for s in symbols if s]  # Remove empties
        _log_info(f"Starting full download for {len(symbols)} stocks...")

    downloaded = 0
    skipped = 0
    failed = 0

    for i, symbol in enumerate(symbols, 1):
        progress = f"[{i}/{len(symbols)}]"

        try:
            _log_info(f"{progress} Fetching {symbol}...")
            df = fetch_price_history(nepse_client, symbol, history_years=history_years)

            if df.empty:
                _log_skip(symbol, "No data returned from API")
                skipped += 1
                continue

            if len(df) < MIN_CANDLES:
                _log_skip(symbol, f"Only {len(df)} candles (minimum: {MIN_CANDLES})")
                skipped += 1
                continue

            save_stock_csv(df, symbol)
            _log_info(f"{progress} ✓ {symbol}: {len(df)} candles saved "
                       f"({df['date'].iloc[0]} → {df['date'].iloc[-1]})")
            downloaded += 1

        except Exception as e:
            _log_error(f"{progress} ✗ {symbol}: {e}")
            failed += 1

        # Rate limit between API calls
        time.sleep(RATE_LIMIT_SECONDS)

    # Summary
    print("\n" + "=" * 60)
    _log_info(f"Download Complete!")
    _log_info(f"  Downloaded: {downloaded}")
    _log_info(f"  Skipped:    {skipped}")
    _log_info(f"  Failed:     {failed}")
    _log_info(f"  Total:      {len(symbols)}")
    _log_info(f"  Data saved to: {DATA_DIR.resolve()}")
    print("=" * 60)


def update_daily(nepse_client) -> None:
    """
    Daily update: fetch today's live market data and append new rows to
    existing stock CSVs.

    This avoids re-downloading all historical data. Only runs after
    the initial full download has been completed.

    Steps:
        1. Fetch live market data (all stocks in one call)
        2. For each stock with an existing CSV, append today's row
        3. Deduplicate by date (in case update runs multiple times)
    """
    if not DATA_DIR.exists() or not list(DATA_DIR.glob("*.csv")):
        _log_error(
            "No existing data found in data/ folder.\n"
            "Run a full download first: python downloader.py"
        )
        return

    live_data = fetch_live_market(nepse_client)
    if not live_data:
        _log_error("No live market data available. Is the market open today?")
        return

    today_str = date.today().strftime("%Y-%m-%d")
    updated = 0
    skipped = 0

    for record in live_data:
        # Normalize the record keys to lowercase
        rec = {k.lower(): v for k, v in record.items()} if isinstance(record, dict) else {}

        # Extract symbol — try multiple possible key names
        symbol = (
            rec.get("symbol", "") or
            rec.get("securityname", "") or
            rec.get("security_name", "") or
            ""
        ).upper().strip()

        if not symbol:
            continue

        # Check if we have existing data for this stock
        existing_df = load_stock_csv(symbol)
        if existing_df.empty:
            skipped += 1
            continue

        # Extract today's OHLCV from the live data record
        try:
            new_row = {
                "date": today_str,
                "open": pd.to_numeric(
                    rec.get("openprice", rec.get("open", rec.get("openprice", None))),
                    errors="coerce"
                ),
                "high": pd.to_numeric(
                    rec.get("highprice", rec.get("high", rec.get("maxprice", None))),
                    errors="coerce"
                ),
                "low": pd.to_numeric(
                    rec.get("lowprice", rec.get("low", rec.get("minprice", None))),
                    errors="coerce"
                ),
                "close": pd.to_numeric(
                    rec.get("closeprice", rec.get("close",
                        rec.get("lasttradedprice", rec.get("lastprice", None)))),
                    errors="coerce"
                ),
                "volume": pd.to_numeric(
                    rec.get("totaltradedsharesquantity",
                        rec.get("totaltradedsharequantity",
                            rec.get("tradedshares",
                                rec.get("totalquantity",
                                    rec.get("volume", None))))),
                    errors="coerce"
                ),
            }
        except Exception:
            _log_warn(f"{symbol}: Could not parse live data fields")
            skipped += 1
            continue

        # Validate — all OHLCV must be valid numbers
        if any(pd.isna(v) for v in new_row.values() if v != today_str):
            _log_skip(symbol, "Incomplete live data (NaN in OHLCV)")
            skipped += 1
            continue

        # Skip if close is 0 (no trading today)
        if new_row["close"] == 0 or new_row["volume"] == 0:
            skipped += 1
            continue

        new_row["volume"] = int(new_row["volume"])

        # Append new row
        new_row_df = pd.DataFrame([new_row])
        combined = pd.concat([existing_df, new_row_df], ignore_index=True)

        # Deduplicate by date — keep last (today's update overwrites)
        combined.drop_duplicates(subset=["date"], keep="last", inplace=True)
        combined.sort_values("date", ascending=True, inplace=True)
        combined.reset_index(drop=True, inplace=True)

        save_stock_csv(combined, symbol)
        updated += 1

    # Summary
    print("\n" + "=" * 60)
    _log_info(f"Daily Update Complete!")
    _log_info(f"  Updated:  {updated} stocks")
    _log_info(f"  Skipped:  {skipped} stocks (no existing data or incomplete)")
    _log_info(f"  Date:     {today_str}")
    print("=" * 60)


# ── CLI Entry Point ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="NEPSE Stock Data Downloader — Downloads OHLCV data for all NEPSE stocks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python downloader.py                  Full download of all ~230 stocks
  python downloader.py --update         Append today's data to existing CSVs
  python downloader.py --symbol NABIL   Download single stock only
  python downloader.py --symbol NABIL --years 3   Download 3 years of history
        """
    )

    parser.add_argument(
        "--update",
        action="store_true",
        help="Append today's live market data only (requires prior full download)"
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Download a single stock symbol (e.g. NABIL, SCB, ADBL)"
    )
    parser.add_argument(
        "--years",
        type=int,
        default=HISTORY_YEARS,
        help=f"Number of years of history to fetch (default: {HISTORY_YEARS})"
    )

    args = parser.parse_args()

    # Use CLI arg for history years (avoids global mutation)
    history_years = args.years

    print("=" * 60)
    print("  NEPSE Stock Data Downloader v1.0")
    print("  Using NepseUnofficialApi (basic-bgnr)")
    print("=" * 60)
    print()

    # Initialize NEPSE client
    nepse_client = _init_nepse()

    if args.update:
        _log_info("Mode: Daily Update (append today's data)")
        update_daily(nepse_client)
    else:
        mode = f"Single Stock: {args.symbol.upper()}" if args.symbol else "Full Download"
        _log_info(f"Mode: {mode}")
        _log_info(f"History: {history_years} years")
        download_all(nepse_client, single_symbol=args.symbol, history_years=history_years)


if __name__ == "__main__":
    main()
