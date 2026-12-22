"""Portfolio-level backtest engine for the BIST 100 4-Layer Hybrid Swing Strategy.

Execution semantics (zero look-ahead):
- All entry and exit signals are computed using data available at the close of day T.
- Orders are filled at the Open of day T+1 with explicit commission + slippage.
- Uninvested cash earns 0% by default (and we also report TL cash-yield sensitivity optional note).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    name: str
    use_regime_filter: bool = True
    regime_ema_fast: int = 20
    regime_ema_slow: int = 50
    regime_mode: str = "close_above_slow"  # "close_above_slow" | "fast_above_slow"
    use_fundamental_filter: bool = False
    use_rs_filter: bool = True
    rs_min: float = 0.0
    min_adx: float = 20.0
    rsi_min: float = 50.0
    rsi_max: float = 70.0
    rvol_min: float = 1.5
    entry_mode: str = "breakout_or_st"  # "breakout_or_st" | "breakout_only" | "st_flip"
    atr_init_stop: float = 2.0
    atr_trail_stop: float = 2.5
    exit_on_st_flip: bool = True
    max_positions: int = 5
    cost_per_side: float = 0.0025  # 0.25% commission + slippage per side (0.50% round-trip)
    min_tl_volume: float = 20_000_000.0  # 20M TL median daily volume (point-in-time liquidity)
    cash_annual_yield: float = 0.0  # Optional money-market (PPF) yield when in cash


@dataclass
class Position:
    symbol: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    stop_price: float
    highest_close: float
    entry_atr: float
    cost_basis: float


@dataclass
class TradeRecord:
    symbol: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: float
    pnl_tl: float
    return_pct: float
    holding_days: int
    exit_reason: str


@dataclass
class BacktestOutput:
    config: StrategyConfig
    equity_curve: pd.Series
    benchmark_curve: pd.Series
    trades: list[TradeRecord]
    metrics: dict[str, Any] = field(default_factory=dict)


def build_fundamental_whitelist(df_fund: pd.DataFrame) -> set[str]:
    """Layer 2: Basic fundamental quality screen to exclude distressed/speculative names."""
    if df_fund is None or df_fund.empty:
        return set()
    df = df_fund.copy()
    # Keep profitable companies without extreme negative equity or absurd valuations
    cond_pe = df["price_earnings_ttm"].isna() | (
        (df["price_earnings_ttm"] > 0) & (df["price_earnings_ttm"] <= 45)
    )
    cond_pb = df["price_book_fq"].isna() | (
        (df["price_book_fq"] > 0) & (df["price_book_fq"] <= 12)
    )
    cond_margin = df["net_margin"].isna() | (df["net_margin"] > 0)
    cond_roe = df["return_on_equity"].isna() | (df["return_on_equity"] > 0)
    passed = df[cond_pe & cond_pb & cond_margin & cond_roe]
    return set(passed["name"].astype(str).tolist())


def compute_regime_series(xu100: pd.DataFrame, cfg: StrategyConfig) -> pd.Series:
    if not cfg.use_regime_filter:
        return pd.Series(True, index=xu100.index)
    close = xu100["Close"]
    e_fast = close.ewm(span=cfg.regime_ema_fast, adjust=False, min_periods=cfg.regime_ema_fast).mean()
    e_slow = close.ewm(span=cfg.regime_ema_slow, adjust=False, min_periods=cfg.regime_ema_slow).mean()
    if cfg.regime_mode == "fast_above_slow":
        return e_fast > e_slow
    return close > e_slow


def run_portfolio_backtest(
    stocks: dict[str, pd.DataFrame],
    xu100: pd.DataFrame,
    cfg: StrategyConfig,
    start_date: str,
    end_date: str | None = None,
    fundamental_whitelist: set[str] | None = None,
    initial_capital: float = 100_000.0,
) -> BacktestOutput:
    """Run daily EOD-signal -> next-open execution portfolio backtest."""
    all_dates = xu100.index
    if end_date:
        sim_dates = all_dates[(all_dates >= pd.Timestamp(start_date)) & (all_dates <= pd.Timestamp(end_date))]
    else:
        sim_dates = all_dates[all_dates >= pd.Timestamp(start_date)]

    if len(sim_dates) < 30:
        raise ValueError("Not enough trading days in simulation window.")

    regime_ok = compute_regime_series(xu100, cfg)

    # Filter universe if fundamental filter enabled
    if cfg.use_fundamental_filter and fundamental_whitelist:
        active_symbols = [s for s in stocks if s in fundamental_whitelist]
    else:
        active_symbols = list(stocks.keys())

    # Pre-index stock dataframes by date lookup for speed
    cash = initial_capital
    positions: dict[str, Position] = {}
    pending_exits: dict[str, str] = {}  # symbol -> reason (decided at T close, executed at T+1 open)
    pending_entries: list[tuple[str, float, float]] = []  # (symbol, score, atr_t)

    equity_values: list[float] = []
    trades: list[TradeRecord] = []
    daily_cash_rate = (1.0 + cfg.cash_annual_yield) ** (1.0 / 252.0) - 1.0 if cfg.cash_annual_yield > 0 else 0.0
    in_market_days = 0
    green_regime_days = 0

    for dt in sim_dates:
        # Accrue optional cash yield (e.g. PPF) on uninvested cash
        if daily_cash_rate > 0 and cash > 0:
            cash *= 1.0 + daily_cash_rate

        # 1) Execute pending EXITS at today's Open
        for sym, reason in list(pending_exits.items()):
            pos = positions.get(sym)
            if pos is None:
                continue
            df_s = stocks[sym]
            if dt not in df_s.index:
                continue
            raw_open = float(df_s.at[dt, "Open"])
            if np.isnan(raw_open) or raw_open <= 0:
                continue
            fill_price = raw_open * (1.0 - cfg.cost_per_side)
            proceeds = pos.shares * fill_price
            cash += proceeds
            pnl = proceeds - pos.cost_basis
            ret_pct = (proceeds / pos.cost_basis) - 1.0
            trades.append(
                TradeRecord(
                    symbol=sym,
                    entry_date=pos.entry_date,
                    exit_date=dt,
                    entry_price=pos.entry_price,
                    exit_price=fill_price,
                    shares=pos.shares,
                    pnl_tl=pnl,
                    return_pct=ret_pct,
                    holding_days=(dt - pos.entry_date).days,
                    exit_reason=reason,
                )
            )
            del positions[sym]
        pending_exits.clear()

        # 2) Execute pending ENTRIES at today's Open
        open_slots = cfg.max_positions - len(positions)
        if open_slots > 0 and pending_entries:
            # Compute current total equity at open for target position sizing
            cur_eq = cash
            for sym, pos in positions.items():
                df_s = stocks[sym]
                px = float(df_s.at[dt, "Open"]) if dt in df_s.index else pos.highest_close
                cur_eq += pos.shares * px
            target_alloc = cur_eq / cfg.max_positions

            for sym, _score, entry_atr in pending_entries:
                if len(positions) >= cfg.max_positions:
                    break
                if sym in positions:
                    continue
                df_s = stocks[sym]
                if dt not in df_s.index:
                    continue
                raw_open = float(df_s.at[dt, "Open"])
                if np.isnan(raw_open) or raw_open <= 0:
                    continue
                alloc = min(target_alloc, cash)
                if alloc < cur_eq * 0.05:  # skip tiny dust allocations
                    continue
                fill_price = raw_open * (1.0 + cfg.cost_per_side)
                shares = alloc / fill_price
                cash -= alloc
                init_stop = raw_open - cfg.atr_init_stop * entry_atr
                positions[sym] = Position(
                    symbol=sym,
                    entry_date=dt,
                    entry_price=fill_price,
                    shares=shares,
                    stop_price=init_stop,
                    highest_close=raw_open,
                    entry_atr=entry_atr,
                    cost_basis=alloc,
                )
        pending_entries.clear()

        # 3) Mark-to-market at today's Close & evaluate END-OF-DAY signals for tomorrow
        day_equity = cash
        for sym, pos in positions.items():
            df_s = stocks[sym]
            if dt in df_s.index:
                close_px = float(df_s.at[dt, "Close"])
                atr_now = float(df_s.at[dt, "atr14"])
                st_dir = int(df_s.at[dt, "st_dir"])
                day_equity += pos.shares * close_px

                # Ratchet trailing stop upward
                if close_px > pos.highest_close:
                    pos.highest_close = close_px
                if not np.isnan(atr_now) and atr_now > 0:
                    trail_stop = pos.highest_close - cfg.atr_trail_stop * atr_now
                    if trail_stop > pos.stop_price:
                        pos.stop_price = trail_stop

                # Check exit conditions (EOD Telegram signal -> exit tomorrow Open)
                if close_px < pos.stop_price:
                    pending_exits[sym] = "ATR_STOP"
                elif cfg.exit_on_st_flip and st_dir == -1:
                    pending_exits[sym] = "ST_FLIP"
            else:
                day_equity += pos.shares * pos.highest_close

        equity_values.append(day_equity)
        if positions:
            in_market_days += 1

        is_green = bool(regime_ok.get(dt, False))
        if is_green:
            green_regime_days += 1

        # 4) Scan for new BUY signals at today's Close (if regime is green)
        if is_green:
            candidates: list[tuple[str, float, float]] = []
            for sym in active_symbols:
                if sym in positions:
                    continue
                df_s = stocks[sym]
                if dt not in df_s.index:
                    continue
                row = df_s.loc[dt]
                close_px = row["Close"]
                ema20_v = row["ema20"]
                ema50_v = row["ema50"]
                adx_v = row["adx14"]
                rsi_v = row["rsi14"]
                rvol_v = row["rvol"]
                atr_v = row["atr14"]
                rs60_v = row["rs60"]
                tl_vol_v = row["tl_vol_20d"]

                if (
                    pd.isna(ema50_v)
                    or pd.isna(adx_v)
                    or pd.isna(rsi_v)
                    or pd.isna(rvol_v)
                    or pd.isna(atr_v)
                    or atr_v <= 0
                ):
                    continue

                # Point-in-time liquidity check
                if pd.isna(tl_vol_v) or tl_vol_v < cfg.min_tl_volume:
                    continue

                # Layer 3.1: Trend + ADX
                if not (close_px > ema50_v and ema20_v > ema50_v and adx_v >= cfg.min_adx):
                    continue

                # Layer 3.2: Relative Strength vs XU100
                if cfg.use_rs_filter:
                    if pd.isna(rs60_v) or rs60_v <= cfg.rs_min:
                        continue

                # Layer 3.3: Trigger (SuperTrend flip or 20-day Donchian breakout)
                if cfg.entry_mode == "breakout_or_st":
                    triggered = bool(row["breakout20"]) or bool(row["st_flip_up"])
                elif cfg.entry_mode == "breakout_only":
                    triggered = bool(row["breakout20"])
                elif cfg.entry_mode == "st_flip":
                    triggered = bool(row["st_flip_up"])
                else:
                    triggered = bool(row["breakout20"])

                if not triggered:
                    continue

                # RSI & Volume confirmation
                if not (cfg.rsi_min <= rsi_v <= cfg.rsi_max):
                    continue
                if rvol_v < cfg.rvol_min:
                    continue

                # Score candidates by Relative Strength + Volume thrust
                score = float(rs60_v if not pd.isna(rs60_v) else 0.0) + 0.1 * float(min(rvol_v, 5.0))
                candidates.append((sym, score, float(atr_v)))

            candidates.sort(key=lambda x: x[1], reverse=True)
            pending_entries = candidates

    equity_curve = pd.Series(equity_values, index=sim_dates, name=cfg.name)
    bench_prices = xu100["Close"].reindex(sim_dates).ffill()
    benchmark_curve = initial_capital * (bench_prices / bench_prices.iloc[0])
    benchmark_curve.name = "XU100"

    metrics = compute_metrics(
        equity_curve=equity_curve,
        benchmark_curve=benchmark_curve,
        trades=trades,
        exposure_pct=100.0 * in_market_days / len(sim_dates),
        green_regime_pct=100.0 * green_regime_days / len(sim_dates),
    )

    return BacktestOutput(
        config=cfg,
        equity_curve=equity_curve,
        benchmark_curve=benchmark_curve,
        trades=trades,
        metrics=metrics,
    )


def compute_metrics(
    equity_curve: pd.Series,
    benchmark_curve: pd.Series,
    trades: list[TradeRecord],
    exposure_pct: float,
    green_regime_pct: float,
) -> dict[str, Any]:
    total_ret = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1.0
    bench_ret = (benchmark_curve.iloc[-1] / benchmark_curve.iloc[0]) - 1.0

    days = (equity_curve.index[-1] - equity_curve.index[0]).days
    years = max(days / 365.25, 0.1)
    cagr = (equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1.0 / years) - 1.0
    bench_cagr = (benchmark_curve.iloc[-1] / benchmark_curve.iloc[0]) ** (1.0 / years) - 1.0

    roll_max = equity_curve.cummax()
    dd = (equity_curve / roll_max) - 1.0
    max_dd = float(dd.min())

    bench_dd = float(((benchmark_curve / benchmark_curve.cummax()) - 1.0).min())

    daily_ret = equity_curve.pct_change().dropna()
    sharpe = (
        float(np.sqrt(252) * daily_ret.mean() / daily_ret.std())
        if len(daily_ret) > 2 and daily_ret.std() > 0
        else 0.0
    )
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    n_trades = len(trades)
    if n_trades > 0:
        wins = [t for t in trades if t.pnl_tl > 0]
        losses = [t for t in trades if t.pnl_tl <= 0]
        win_rate = 100.0 * len(wins) / n_trades
        gross_profit = sum(t.pnl_tl for t in wins)
        gross_loss = abs(sum(t.pnl_tl for t in losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        avg_win = float(np.mean([t.return_pct for t in wins])) * 100.0 if wins else 0.0
        avg_loss = float(np.mean([t.return_pct for t in losses])) * 100.0 if losses else 0.0
        avg_hold = float(np.mean([t.holding_days for t in trades]))
    else:
        win_rate = profit_factor = avg_win = avg_loss = avg_hold = 0.0

    return {
        "total_return_pct": total_ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "max_dd_pct": max_dd * 100.0,
        "sharpe": sharpe,
        "calmar": calmar,
        "bench_return_pct": bench_ret * 100.0,
        "bench_cagr_pct": bench_cagr * 100.0,
        "bench_max_dd_pct": bench_dd * 100.0,
        "n_trades": n_trades,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "avg_hold_days": avg_hold,
        "exposure_pct": exposure_pct,
        "green_regime_pct": green_regime_pct,
    }
