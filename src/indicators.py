"""Vectorized technical indicators for BIST swing-trading strategy."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr_val = atr(df, period)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean() / atr_val.replace(0.0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean() / atr_val.replace(0.0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """Compute SuperTrend line and direction (+1 bullish, -1 bearish)."""
    hl2 = (df["High"] + df["Low"]) / 2.0
    atr_val = atr(df, period)

    upper_basic = hl2 + multiplier * atr_val
    lower_basic = hl2 - multiplier * atr_val

    close = df["Close"].to_numpy(dtype=float)
    ub = upper_basic.to_numpy(dtype=float)
    lb = lower_basic.to_numpy(dtype=float)

    n = len(df)
    final_upper = np.full(n, np.nan)
    final_lower = np.full(n, np.nan)
    direction = np.zeros(n, dtype=int)
    st_line = np.full(n, np.nan)

    first_valid = int(np.argmax(~np.isnan(ub))) if np.any(~np.isnan(ub)) else n
    if first_valid >= n:
        return pd.DataFrame({"st_line": st_line, "st_dir": direction}, index=df.index)

    final_upper[first_valid] = ub[first_valid]
    final_lower[first_valid] = lb[first_valid]
    direction[first_valid] = 1
    st_line[first_valid] = final_lower[first_valid]

    for i in range(first_valid + 1, n):
        if np.isnan(ub[i]) or np.isnan(lb[i]):
            final_upper[i] = final_upper[i - 1]
            final_lower[i] = final_lower[i - 1]
            direction[i] = direction[i - 1]
            st_line[i] = st_line[i - 1]
            continue

        if ub[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = ub[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if lb[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = lb[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == 1:
            if close[i] < final_lower[i]:
                direction[i] = -1
                st_line[i] = final_upper[i]
            else:
                direction[i] = 1
                st_line[i] = final_lower[i]
        else:
            if close[i] > final_upper[i]:
                direction[i] = 1
                st_line[i] = final_lower[i]
            else:
                direction[i] = -1
                st_line[i] = final_upper[i]

    return pd.DataFrame({"st_line": st_line, "st_dir": direction}, index=df.index)


def enrich_stock_df(df: pd.DataFrame, xu100_close: pd.Series) -> pd.DataFrame:
    """Attach all indicators needed by the 4-layer BIST hybrid strategy."""
    out = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    out["ema20"] = ema(out["Close"], 20)
    out["ema50"] = ema(out["Close"], 50)
    out["ema200"] = ema(out["Close"], 200)
    out["rsi14"] = rsi(out["Close"], 14)
    out["atr14"] = atr(out, 14)
    out["adx14"] = adx(out, 14)

    st = supertrend(out, period=10, multiplier=3.0)
    out["st_line"] = st["st_line"]
    out["st_dir"] = st["st_dir"]
    out["st_flip_up"] = (out["st_dir"] == 1) & (out["st_dir"].shift(1) == -1)

    # 20-day Donchian breakout (prior 20 highs, avoiding look-ahead)
    out["high20_prev"] = out["High"].rolling(20, min_periods=20).max().shift(1)
    out["breakout20"] = out["Close"] > out["high20_prev"]

    # Relative volume & TL liquidity
    out["vol_sma20"] = out["Volume"].rolling(20, min_periods=20).mean()
    out["rvol"] = out["Volume"] / out["vol_sma20"].replace(0.0, np.nan)
    out["tl_vol_20d"] = (out["Close"] * out["Volume"]).rolling(20, min_periods=20).median()

    # Relative Strength vs XU100 (20d & 60d excess return)
    idx_aligned = xu100_close.reindex(out.index).ffill()
    stock_ret20 = out["Close"].pct_change(20)
    idx_ret20 = idx_aligned.pct_change(20)
    stock_ret60 = out["Close"].pct_change(60)
    idx_ret60 = idx_aligned.pct_change(60)
    out["rs20"] = stock_ret20 - idx_ret20
    out["rs60"] = stock_ret60 - idx_ret60

    return out
