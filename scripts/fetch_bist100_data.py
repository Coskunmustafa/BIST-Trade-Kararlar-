"""Download and cache BIST 100 historical OHLCV + XU100 index + fundamentals."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import truststore
truststore.inject_into_ssl()

import borsapy as bp
import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_tv_fundamentals(symbols: list[str]) -> pd.DataFrame:
    """Fetch current BIST fundamental metrics from TradingView turkey scanner."""
    url = "https://scanner.tradingview.com/turkey/scan"
    cols = [
        "name",
        "close",
        "market_cap_basic",
        "price_earnings_ttm",
        "price_book_fq",
        "return_on_equity",
        "net_margin",
        "debt_to_equity",
        "average_volume_30d_calc",
        "sector",
    ]
    payload = {
        "symbols": {"tickers": [f"BIST:{s}" for s in symbols]},
        "columns": cols,
    }
    resp = httpx.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    rows = []
    for item in resp.json().get("data", []):
        row = dict(zip(cols, item.get("d", [])))
        rows.append(row)
    return pd.DataFrame(rows)


def fetch_one_history(symbol: str, period: str = "5y") -> tuple[str, pd.DataFrame | None, str | None]:
    for attempt in range(3):
        try:
            df = bp.Ticker(symbol).history(period=period, interval="1d")
            if df is not None and not df.empty:
                df = df.copy()
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df = df[~df.index.duplicated(keep="last")].sort_index()
                return symbol, df, None
        except Exception as exc:
            err = str(exc)
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
            else:
                return symbol, None, err
    return symbol, None, "Empty DataFrame"


def main() -> int:
    print("1/4 Fetching XU100 index history (5y)...")
    try:
        xu100_idx = bp.Index("XU100")
        df_idx = xu100_idx.history(period="5y", interval="1d")
        if df_idx is None or df_idx.empty:
            print("ERROR: XU100 history returned empty.", file=sys.stderr)
            return 1
        df_idx = df_idx.copy()
        df_idx.index = pd.to_datetime(df_idx.index).tz_localize(None).normalize()
        df_idx = df_idx[~df_idx.index.duplicated(keep="last")].sort_index()
        df_idx.to_csv(DATA_DIR / "xu100_index.csv")
        print(f"    XU100 rows: {len(df_idx)} ({df_idx.index.min().date()} -> {df_idx.index.max().date()})")
    except Exception as exc:
        print(f"ERROR fetching XU100: {exc}", file=sys.stderr)
        return 1

    print("2/4 Fetching XU100 component symbols...")
    symbols = sorted(set(xu100_idx.component_symbols))
    if not symbols:
        print("ERROR: No XU100 symbols returned.", file=sys.stderr)
        return 1
    (DATA_DIR / "xu100_symbols.json").write_text(json.dumps(symbols, indent=2), encoding="utf-8")
    print(f"    Found {len(symbols)} symbols.")

    print("3/4 Fetching TradingView fundamentals snapshot...")
    try:
        df_fund = fetch_tv_fundamentals(symbols)
        df_fund.to_csv(DATA_DIR / "fundamentals.csv", index=False)
        print(f"    Fundamentals rows: {len(df_fund)}")
    except Exception as exc:
        print(f"    WARN: Fundamentals fetch failed: {exc}")

    print("4/4 Downloading 5y daily OHLCV for all BIST 100 symbols...")
    ohlcv: dict[str, pd.DataFrame] = {}
    failed: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(fetch_one_history, sym, "5y"): sym for sym in symbols}
        done = 0
        for fut in as_completed(futures):
            sym, df, err = fut.result()
            done += 1
            if df is not None:
                ohlcv[sym] = df
            else:
                failed[sym] = err or "unknown"
            if done % 20 == 0 or done == len(symbols):
                print(f"    Progress: {done}/{len(symbols)} (ok={len(ohlcv)}, fail={len(failed)})")

    pd.to_pickle(ohlcv, DATA_DIR / "bist100_ohlcv.pkl")
    if failed:
        (DATA_DIR / "failed_symbols.json").write_text(json.dumps(failed, indent=2), encoding="utf-8")
        print(f"    Failed symbols ({len(failed)}): {list(failed.keys())[:10]}")

    print(f"DONE! Saved {len(ohlcv)} stocks to {DATA_DIR / 'bist100_ohlcv.pkl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
