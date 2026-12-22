"""Live BIST 100 Signal Engine — M2/M4/M5 Winner Strategy.

Rules:
1. Regime Hysteresis: XU100 vs EMA(100) with 3-day confirmation.
   - Green -> Equity mode (new entries allowed).
   - Red   -> Defensive mode (Cash / PPF, exit all open holdings).
2. Liquidity & Fundamental Quality Filter:
   - Universe: Official BIST 100 components.
   - Top 75% by 20-day median TL volume.
   - Optional Fundamental Quality Filter (TradingView Turkey scanner):
     PE in (0, 45], PB in (0, 12], ROE > 0, Net Margin > 0 (NaN allowed).
3. Risk-Adjusted Momentum Ranking:
   - Score = (0.5 * ret_60d_skip5 + 0.5 * ret_120d_skip5) / vol_60d
   - Eligible: Close > EMA(100), ret_60d > 0, RSI(14) < 78.
4. Rank Hold-Buffer & Daily Risk Check:
   - Rebalance every 20 trading days (or when entering Green regime from cash):
     Buy Top 6; keep existing positions if still in Top 18 and healthy.
   - Daily stop check: Exit any holding if Close < EMA(100) * 0.97.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

import borsapy as bp
import httpx
import numpy as np
import pandas as pd

from src.backtest import build_fundamental_whitelist
from src.indicators import atr, ema, rsi


@dataclass
class LiveConfig:
    top_k: int = 6
    keep_rank: int = 18
    rebal_trading_days: int = 20
    regime_ema: int = 100
    regime_confirm_days: int = 3
    stock_trend_ema: int = 100
    stop_buffer: float = 0.97  # -3% below EMA100 triggers daily stop
    rsi_max: float = 78.0
    use_fundamental_filter: bool = True
    history_period: str = "1y"


@dataclass
class SignalReport:
    as_of_date: str
    xu100_close: float
    xu100_ema100: float
    regime_is_green: bool
    regime_changed: bool
    regime_prev_green: bool
    is_rebalance_day: bool
    buys: list[dict[str, Any]] = field(default_factory=list)
    sells: list[dict[str, Any]] = field(default_factory=list)
    holds: list[dict[str, Any]] = field(default_factory=list)
    top_watchlist: list[dict[str, Any]] = field(default_factory=list)
    fundamental_count: int = 0
    universe_count: int = 0
    errors: list[str] = field(default_factory=list)


def fetch_tv_fundamentals(symbols: list[str]) -> pd.DataFrame:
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
    rows = [dict(zip(cols, item.get("d", []))) for item in resp.json().get("data", [])]
    return pd.DataFrame(rows)


def _fetch_one(symbol: str, period: str) -> tuple[str, pd.DataFrame | None]:
    for attempt in range(3):
        try:
            df = bp.Ticker(symbol).history(period=period, interval="1d")
            if df is not None and not df.empty:
                df = df.copy()
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df = df[~df.index.duplicated(keep="last")].sort_index()
                return symbol, df
        except Exception:
            if attempt < 2:
                time.sleep(0.7 * (attempt + 1))
    return symbol, None


def compute_hysteresis_state(idx_close: pd.Series, ema_span: int = 100, confirm_days: int = 3) -> tuple[bool, bool, int]:
    """Compute (current_green, previous_green, current_opposite_streak) from index history."""
    ma = ema(idx_close, ema_span)
    above = (idx_close > ma).fillna(False).to_numpy()
    cur = False
    prev = False
    streak = 0
    for is_ab in above:
        prev = cur
        if is_ab != cur:
            streak += 1
            if streak >= confirm_days:
                cur = bool(is_ab)
                streak = 0
        else:
            streak = 0
    return cur, prev, streak


def load_state(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "initialized": False,
        "last_run_date": None,
        "regime_is_green": None,
        "trading_days_since_rebal": 0,
        "positions": {},  # sym -> {entry_date, entry_price, last_close, ema100, rank}
    }


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def run_daily_scan(
    state_path: Path,
    cfg: LiveConfig | None = None,
    use_cached_data_dir: Path | None = None,
) -> tuple[SignalReport, dict[str, Any]]:
    """Run live (or cached) scan and return (SignalReport, updated_state)."""
    cfg = cfg or LiveConfig()
    state = load_state(state_path)
    errors: list[str] = []

    if use_cached_data_dir is not None:
        xu100 = pd.read_csv(use_cached_data_dir / "xu100_index.csv", index_col=0, parse_dates=True)
        ohlcv: dict[str, pd.DataFrame] = pd.read_pickle(use_cached_data_dir / "bist100_ohlcv.pkl")
        symbols = sorted(ohlcv.keys())
        fund_csv = use_cached_data_dir / "fundamentals.csv"
        df_fund = pd.read_csv(fund_csv) if fund_csv.exists() else pd.DataFrame()
    else:
        xu100_obj = bp.Index("XU100")
        xu100 = xu100_obj.history(period=cfg.history_period, interval="1d")
        if xu100 is None or xu100.empty:
            raise RuntimeError("XU100 verisi çekilemedi.")
        xu100 = xu100.copy()
        xu100.index = pd.to_datetime(xu100.index).tz_localize(None).normalize()
        xu100 = xu100[~xu100.index.duplicated(keep="last")].sort_index()

        symbols = sorted(set(xu100_obj.component_symbols))
        if not symbols:
            raise RuntimeError("XU100 bileşen listesi alınamadı.")

        try:
            df_fund = fetch_tv_fundamentals(symbols)
        except Exception as exc:
            df_fund = pd.DataFrame()
            errors.append(f"Temel veri çekilemedi (sadece teknik+likidite ile devam edildi): {exc}")

        ohlcv = {}
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(_fetch_one, s, cfg.history_period): s for s in symbols}
            for fut in as_completed(futs):
                sym, df = fut.result()
                if df is not None and len(df) >= 130:
                    ohlcv[sym] = df

    as_of_dt = xu100.index[-1]
    as_of_str = str(as_of_dt.date())

    # 1. Layer 1 — Regime Hysteresis
    xu100_ema = ema(xu100["Close"], cfg.regime_ema)
    xu100_close_now = float(xu100["Close"].iloc[-1])
    xu100_ema_now = float(xu100_ema.iloc[-1])
    regime_green, prev_green_calc, _ = compute_hysteresis_state(
        xu100["Close"], ema_span=cfg.regime_ema, confirm_days=cfg.regime_confirm_days
    )

    if state["initialized"] and state["regime_is_green"] is not None:
        prev_green = bool(state["regime_is_green"])
    else:
        prev_green = prev_green_calc
    regime_changed = (regime_green != prev_green) and bool(state["initialized"])

    # 2. Layer 2 — Fundamental Whitelist
    whitelist: set[str] = set()
    if cfg.use_fundamental_filter and not df_fund.empty:
        whitelist = build_fundamental_whitelist(df_fund)

    # 3. Layer 3 — Per-stock metrics & Risk-Adjusted Momentum
    rows = []
    for sym, df in ohlcv.items():
        if len(df) < 130:
            continue
        close = df["Close"]
        c_now = float(close.iloc[-1])
        e100 = float(ema(close, cfg.stock_trend_ema).iloc[-1])
        r14 = float(rsi(close, 14).iloc[-1])
        atr14 = float(atr(df, 14).iloc[-1])
        tl_vol20 = float((close * df["Volume"]).tail(20).median())

        ret60 = float(close.iloc[-1] / close.iloc[-61] - 1.0)
        ret_60_skip5 = float(close.iloc[-6] / close.iloc[-66] - 1.0)
        ret_120_skip5 = float(close.iloc[-6] / close.iloc[-126] - 1.0)
        vol60 = float(close.pct_change().tail(60).std() * np.sqrt(252))
        score = (0.5 * ret_60_skip5 + 0.5 * ret_120_skip5) / vol60 if vol60 > 0 else np.nan

        rows.append({
            "symbol": sym,
            "close": round(c_now, 2),
            "ema100": round(e100, 2),
            "stop_level": round(e100 * cfg.stop_buffer, 2),
            "atr14": round(atr14, 2),
            "rsi14": round(r14, 1),
            "ret60_pct": round(ret60 * 100.0, 1),
            "vol60_pct": round(vol60 * 100.0, 1),
            "score": round(float(score), 3) if not np.isnan(score) else np.nan,
            "tl_vol20": tl_vol20,
            "fund_ok": (sym in whitelist) if whitelist else True,
        })

    df_metrics = pd.DataFrame(rows).set_index("symbol")
    liq_cut = float(df_metrics["tl_vol20"].quantile(0.25))

    eligible_mask = (
        (df_metrics["close"] > df_metrics["ema100"])
        & (df_metrics["ret60_pct"] > 0.0)
        & (df_metrics["rsi14"] < cfg.rsi_max)
        & (df_metrics["tl_vol20"] >= liq_cut)
        & (df_metrics["score"].notna())
        & (df_metrics["fund_ok"])
    )
    ranked = df_metrics[eligible_mask].sort_values("score", ascending=False).copy()
    ranked["rank"] = range(1, len(ranked) + 1)

    # Top 10 watchlist for visibility
    top_watchlist = []
    for sym, r in ranked.head(10).iterrows():
        top_watchlist.append({
            "rank": int(r["rank"]),
            "symbol": sym,
            "close": float(r["close"]),
            "score": float(r["score"]),
            "ret60_pct": float(r["ret60_pct"]),
            "rsi14": float(r["rsi14"]),
            "stop_level": float(r["stop_level"]),
        })

    # 4. Layer 4 — Portfolio Transitions (Buys, Sells, Holds)
    positions: dict[str, dict[str, Any]] = dict(state.get("positions", {}))
    days_since_rebal = int(state.get("trading_days_since_rebal", 0))
    if state.get("last_run_date") != as_of_str:
        days_since_rebal += 1

    buys: list[dict[str, Any]] = []
    sells: list[dict[str, Any]] = []
    holds: list[dict[str, Any]] = []
    is_rebalance_day = False

    if not regime_green:
        # Defensive Mode: liquidate all open positions -> Cash / PPF
        for sym, pos in list(positions.items()):
            cur_px = float(df_metrics.at[sym, "close"]) if sym in df_metrics.index else float(pos["entry_price"])
            pnl_pct = (cur_px / float(pos["entry_price"]) - 1.0) * 100.0
            sells.append({
                "symbol": sym,
                "price": cur_px,
                "entry_price": float(pos["entry_price"]),
                "pnl_pct": round(pnl_pct, 2),
                "reason": "XU100 DEFANSİF REJİM (EMA100 3g Kırılımı → Nakit/PPF)",
            })
            del positions[sym]
        days_since_rebal = 0
    else:
        need_rebal = (
            (not state["initialized"])
            or (len(positions) == 0)
            or (days_since_rebal >= cfg.rebal_trading_days)
        )
        if need_rebal:
            is_rebalance_day = True
            top_keep_set = set(ranked.head(cfg.keep_rank).index.tolist())

            # Sell positions outside Top keep_rank or broken below EMA100*0.97
            for sym in list(positions.keys()):
                pos = positions[sym]
                if sym not in df_metrics.index:
                    continue
                cur_px = float(df_metrics.at[sym, "close"])
                stop_px = float(df_metrics.at[sym, "stop_level"])
                pnl_pct = (cur_px / float(pos["entry_price"]) - 1.0) * 100.0
                if cur_px < stop_px:
                    sells.append({
                        "symbol": sym,
                        "price": cur_px,
                        "entry_price": float(pos["entry_price"]),
                        "pnl_pct": round(pnl_pct, 2),
                        "reason": f"EMA100 STOP ({stop_px:.2f} TL altı)",
                    })
                    del positions[sym]
                elif sym not in top_keep_set:
                    sells.append({
                        "symbol": sym,
                        "price": cur_px,
                        "entry_price": float(pos["entry_price"]),
                        "pnl_pct": round(pnl_pct, 2),
                        "reason": f"MOMENTUM ROTASYON (İlk {cfg.keep_rank} dışına düştü)",
                    })
                    del positions[sym]

            # Fill open slots up to top_k
            slots_free = cfg.top_k - len(positions)
            if slots_free > 0:
                for sym, r in ranked.iterrows():
                    if slots_free <= 0:
                        break
                    if sym in positions:
                        continue
                    buys.append({
                        "symbol": sym,
                        "rank": int(r["rank"]),
                        "price": float(r["close"]),
                        "stop_level": float(r["stop_level"]),
                        "score": float(r["score"]),
                        "ret60_pct": float(r["ret60_pct"]),
                        "rsi14": float(r["rsi14"]),
                    })
                    positions[sym] = {
                        "entry_date": as_of_str,
                        "entry_price": float(r["close"]),
                        "stop_level": float(r["stop_level"]),
                        "rank": int(r["rank"]),
                    }
                    slots_free -= 1
            days_since_rebal = 0
        else:
            # Non-rebalance day: daily protective stop check only
            for sym in list(positions.keys()):
                pos = positions[sym]
                if sym not in df_metrics.index:
                    continue
                cur_px = float(df_metrics.at[sym, "close"])
                stop_px = float(df_metrics.at[sym, "stop_level"])
                if cur_px < stop_px:
                    pnl_pct = (cur_px / float(pos["entry_price"]) - 1.0) * 100.0
                    sells.append({
                        "symbol": sym,
                        "price": cur_px,
                        "entry_price": float(pos["entry_price"]),
                        "pnl_pct": round(pnl_pct, 2),
                        "reason": f"GÜNLÜK EMA100 STOP ({stop_px:.2f} TL altı)",
                    })
                    del positions[sym]

        # Build holds summary for remaining positions (excluding today's brand-new buys)
        bought_syms = {b["symbol"] for b in buys}
        for sym, pos in positions.items():
            if sym in bought_syms:
                continue
            cur_px = float(df_metrics.at[sym, "close"]) if sym in df_metrics.index else float(pos["entry_price"])
            stop_px = float(df_metrics.at[sym, "stop_level"]) if sym in df_metrics.index else float(pos["stop_level"])
            rank_now = int(ranked.at[sym, "rank"]) if sym in ranked.index else None
            pnl_pct = (cur_px / float(pos["entry_price"]) - 1.0) * 100.0
            pos["stop_level"] = stop_px
            pos["rank"] = rank_now
            holds.append({
                "symbol": sym,
                "price": cur_px,
                "entry_price": float(pos["entry_price"]),
                "pnl_pct": round(pnl_pct, 2),
                "stop_level": stop_px,
                "rank": rank_now,
            })

    new_state = {
        "initialized": True,
        "last_run_date": as_of_str,
        "regime_is_green": regime_green,
        "trading_days_since_rebal": days_since_rebal,
        "positions": positions,
    }

    report = SignalReport(
        as_of_date=as_of_str,
        xu100_close=round(xu100_close_now, 2),
        xu100_ema100=round(xu100_ema_now, 2),
        regime_is_green=regime_green,
        regime_changed=regime_changed,
        regime_prev_green=prev_green,
        is_rebalance_day=is_rebalance_day,
        buys=buys,
        sells=sells,
        holds=holds,
        top_watchlist=top_watchlist,
        fundamental_count=len(whitelist),
        universe_count=len(ohlcv),
        errors=errors,
    )
    return report, new_state
