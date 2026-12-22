"""Compare 4 distinct quantitative methodologies on BIST 100 across two market regimes:
- Regime 1 (Bull/Inflation): 2021-01-01 -> 2023-12-31
- Regime 2 (High-rate/Choppy): 2024-01-01 -> 2026-12-22
- Full 6-Year Period: 2021-01-01 -> 2026-12-22

All strategies use zero look-ahead (signal at Day T close -> fill at Day T+1 open)
and realistic BIST retail costs (0.25% per side = 0.50% round-trip).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indicators import adx, atr, ema, rsi

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_panel(raw_ohlcv: dict[str, pd.DataFrame], xu100: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build aligned Date x Symbol panels for fast, clean vectorized portfolio simulation."""
    dates = xu100.index
    syms = sorted([s for s, df in raw_ohlcv.items() if len(df) >= 120])

    fields = ["Open", "High", "Low", "Close", "Volume"]
    panels: dict[str, pd.DataFrame] = {}
    for f in fields:
        cols = {}
        for s in syms:
            cols[s] = raw_ohlcv[s][f].reindex(dates)
        panels[f] = pd.DataFrame(cols, index=dates)

    close = panels["Close"]
    high = panels["High"]
    low = panels["Low"]
    vol = panels["Volume"]

    panels["ema20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
    panels["ema50"] = close.ewm(span=50, adjust=False, min_periods=50).mean()
    panels["ema100"] = close.ewm(span=100, adjust=False, min_periods=100).mean()
    panels["ema200"] = close.ewm(span=200, adjust=False, min_periods=200).mean()

    # RSI(2) & RSI(5) & RSI(14)
    for p in (2, 5, 14):
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        ag = gain.ewm(alpha=1 / p, adjust=False, min_periods=p).mean()
        al = loss.ewm(alpha=1 / p, adjust=False, min_periods=p).mean()
        rs = ag / al.replace(0.0, np.nan)
        panels[f"rsi{p}"] = 100.0 - (100.0 / (1.0 + rs))

    # ATR(14)
    prev_c = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_c).abs(), (low - prev_c).abs()))
    panels["atr14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    # Returns & Realized Volatility
    daily_ret = close.pct_change()
    panels["ret5"] = close.pct_change(5)
    panels["ret20"] = close.pct_change(20)
    panels["ret60"] = close.pct_change(60)
    panels["ret120"] = close.pct_change(120)
    panels["vol20"] = daily_ret.rolling(20, min_periods=20).std() * np.sqrt(252)
    panels["vol60"] = daily_ret.rolling(60, min_periods=40).std() * np.sqrt(252)

    # Risk-adjusted momentum (skip last 5 days to avoid short-term BIST mean-reversion!)
    ret_60_skip5 = close.shift(5) / close.shift(65) - 1.0
    ret_120_skip5 = close.shift(5) / close.shift(125) - 1.0
    panels["mom_sharpe_60"] = ret_60_skip5 / panels["vol60"].replace(0.0, np.nan)
    panels["mom_sharpe_blend"] = (0.5 * ret_60_skip5 + 0.5 * ret_120_skip5) / panels["vol60"].replace(0.0, np.nan)

    # Liquidity (20-day median TL volume)
    panels["tl_vol20"] = (close * vol).rolling(20, min_periods=20).median()

    # Relative strength vs XU100
    idx_c = xu100["Close"].reindex(dates).ffill()
    panels["rs60"] = panels["ret60"].sub(idx_c.pct_change(60), axis=0)
    panels["rs20"] = panels["ret20"].sub(idx_c.pct_change(20), axis=0)

    # 20d Donchian High & Volatility Contraction Ratio
    panels["high20_prev"] = high.rolling(20, min_periods=20).max().shift(1)
    panels["vcr"] = panels["vol20"] / panels["vol60"].replace(0.0, np.nan)

    return panels


def eval_curve(eq: pd.Series, bench: pd.Series, n_trades: int, win_rate: float, exposure: float) -> dict:
    tot = (eq.iloc[-1] / eq.iloc[0] - 1.0) * 100.0
    btot = (bench.iloc[-1] / bench.iloc[0] - 1.0) * 100.0
    yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.1)
    cagr = ((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / yrs) - 1.0) * 100.0
    bcagr = ((bench.iloc[-1] / bench.iloc[0]) ** (1.0 / yrs) - 1.0) * 100.0
    dd = ((eq / eq.cummax()) - 1.0).min() * 100.0
    bdd = ((bench / bench.cummax()) - 1.0).min() * 100.0
    dr = eq.pct_change().dropna()
    sharpe = float(np.sqrt(252) * dr.mean() / dr.std()) if dr.std() > 0 else 0.0
    bdr = bench.pct_change().dropna()
    bsharpe = float(np.sqrt(252) * bdr.mean() / bdr.std()) if bdr.std() > 0 else 0.0
    calmar = cagr / abs(dd) if dd < 0 else 0.0
    return {
        "Tot%": round(tot, 1),
        "CAGR%": round(cagr, 1),
        "MaxDD%": round(dd, 1),
        "Sharpe": round(sharpe, 2),
        "Calmar": round(calmar, 2),
        "Trades": n_trades,
        "Win%": round(win_rate, 1),
        "Exp%": round(exposure, 1),
        "B_Tot%": round(btot, 1),
        "B_CAGR%": round(bcagr, 1),
        "B_MaxDD%": round(bdd, 1),
        "B_Sharpe": round(bsharpe, 2),
    }


def sim_pullback_in_uptrend(
    panels: dict[str, pd.DataFrame],
    xu100: pd.DataFrame,
    start: str,
    end: str,
    max_pos: int = 5,
    rsi_entry: float = 20.0,
    rsi_exit: float = 70.0,
    max_hold: int = 12,
    stop_atr: float = 2.5,
    use_regime: bool = True,
    cost: float = 0.0025,
    cash_yield: float = 0.0,
) -> tuple[pd.Series, dict]:
    """Method A: Buy strong uptrending BIST leaders on short-term RSI(2)/RSI(5) panic dips, exit on bounce."""
    dates = xu100.index[(xu100.index >= start) & (xu100.index <= end)]
    idx_c = xu100["Close"]
    idx_ema50 = idx_c.ewm(span=50, adjust=False, min_periods=50).mean()
    idx_ema100 = idx_c.ewm(span=100, adjust=False, min_periods=100).mean()
    regime = (idx_c > idx_ema100) if use_regime else pd.Series(True, index=xu100.index)

    cash = 100_000.0
    daily_cash = (1.0 + cash_yield) ** (1.0 / 252.0) - 1.0 if cash_yield > 0 else 0.0
    # pos[sym] = (shares, entry_px, stop_px, entry_dt, cost_basis)
    pos: dict[str, tuple[float, float, float, pd.Timestamp, float]] = {}
    pend_exit: list[str] = []
    pend_entry: list[tuple[str, float]] = []

    eq_vals = []
    trade_rets = []
    in_mkt = 0

    op = panels["Open"]
    cl = panels["Close"]
    e50 = panels["ema50"]
    e200 = panels["ema200"]
    r2 = panels["rsi2"]
    r5 = panels["rsi5"]
    at = panels["atr14"]
    rs60 = panels["rs60"]
    tlv = panels["tl_vol20"]

    for dt in dates:
        if daily_cash > 0 and cash > 0:
            cash *= 1.0 + daily_cash

        # Exits at Open
        for s in pend_exit:
            if s not in pos:
                continue
            px = op.at[dt, s]
            if pd.isna(px) or px <= 0:
                continue
            sh, epx, stp, edt, cb = pos.pop(s)
            proc = sh * px * (1.0 - cost)
            cash += proc
            trade_rets.append(proc / cb - 1.0)
        pend_exit = []

        # Entries at Open
        if pend_entry and len(pos) < max_pos:
            cur_eq = cash + sum(sh * (op.at[dt, s] if not pd.isna(op.at[dt, s]) else epx) for s, (sh, epx, _, _, _) in pos.items())
            alloc_target = cur_eq / max_pos
            for s, atr_v in pend_entry:
                if len(pos) >= max_pos or s in pos:
                    continue
                px = op.at[dt, s]
                if pd.isna(px) or px <= 0:
                    continue
                alloc = min(alloc_target, cash)
                if alloc < cur_eq * 0.05:
                    continue
                fill = px * (1.0 + cost)
                sh = alloc / fill
                cash -= alloc
                pos[s] = (sh, fill, px - stop_atr * atr_v, dt, alloc)
        pend_entry = []

        # Mark to market & evaluate EOD exits
        day_eq = cash
        for s, (sh, epx, stp, edt, cb) in pos.items():
            cpx = cl.at[dt, s]
            if pd.isna(cpx):
                day_eq += sh * epx
                continue
            day_eq += sh * cpx
            r2_v = r2.at[dt, s]
            held = (dt - edt).days
            if cpx < stp or (not pd.isna(r2_v) and r2_v >= rsi_exit) or held >= max_hold:
                pend_exit.append(s)
        eq_vals.append(day_eq)
        if pos:
            in_mkt += 1

        # Evaluate EOD entries (Trend + Short-Term Pullback)
        if bool(regime.get(dt, False)):
            c_row = cl.loc[dt]
            e50_row = e50.loc[dt]
            e200_row = e200.loc[dt]
            r2_row = r2.loc[dt]
            r5_row = r5.loc[dt]
            rs_row = rs60.loc[dt]
            tlv_row = tlv.loc[dt]
            atr_row = at.loc[dt]

            # Dynamic top-70 liquid BIST 100
            liq_cut = tlv_row.quantile(0.25)
            cond = (
                (c_row > e50_row)
                & (e50_row > e200_row)
                & (r2_row < rsi_entry)
                & (r5_row < 40.0)
                & (rs_row > 0.0)
                & (tlv_row >= liq_cut)
                & (atr_row > 0)
            )
            cands = cond[cond].index.tolist()
            cands = [s for s in cands if s not in pos]
            # Rank by deepest oversold + highest relative strength
            cands.sort(key=lambda s: (float(rs_row[s]) - 0.01 * float(r2_row[s])), reverse=True)
            pend_entry = [(s, float(atr_row[s])) for s in cands]

    eq = pd.Series(eq_vals, index=dates)
    bench = 100_000.0 * (idx_c.reindex(dates) / idx_c.reindex(dates).iloc[0])
    wr = 100.0 * sum(1 for r in trade_rets if r > 0) / len(trade_rets) if trade_rets else 0.0
    return eq, eval_curve(eq, bench, len(trade_rets), wr, 100.0 * in_mkt / len(dates))


def sim_momentum_rotation(
    panels: dict[str, pd.DataFrame],
    xu100: pd.DataFrame,
    start: str,
    end: str,
    top_k: int = 6,
    rebal_days: int = 10,
    regime_ema: int = 50,
    use_abs_mom: bool = True,
    score_col: str = "mom_sharpe_blend",
    cost: float = 0.0025,
    cash_yield: float = 0.0,
) -> tuple[pd.Series, dict]:
    """Method B/C: Periodic Risk-Adjusted Momentum Rotation with XU100 Regime Cash-Out."""
    dates = xu100.index[(xu100.index >= start) & (xu100.index <= end)]
    idx_c = xu100["Close"]
    idx_ema = idx_c.ewm(span=regime_ema, adjust=False, min_periods=regime_ema).mean()
    regime = idx_c > idx_ema

    cash = 100_000.0
    daily_cash = (1.0 + cash_yield) ** (1.0 / 252.0) - 1.0 if cash_yield > 0 else 0.0
    pos: dict[str, tuple[float, float]] = {}  # sym -> (shares, cost_basis)
    target_syms: list[str] | None = None

    eq_vals = []
    trade_rets = []
    in_mkt = 0

    op = panels["Open"]
    cl = panels["Close"]
    e50 = panels["ema50"]
    score_df = panels[score_col]
    ret60 = panels["ret60"]
    tlv = panels["tl_vol20"]
    r14 = panels["rsi14"]

    for i, dt in enumerate(dates):
        if daily_cash > 0 and cash > 0:
            cash *= 1.0 + daily_cash

        # Execute rebalance decided at previous close
        if target_syms is not None:
            target_set = set(target_syms)
            # Sell stocks not in target
            for s in list(pos.keys()):
                if s not in target_set:
                    px = op.at[dt, s]
                    if pd.isna(px) or px <= 0:
                        continue
                    sh, cb = pos.pop(s)
                    proc = sh * px * (1.0 - cost)
                    cash += proc
                    trade_rets.append(proc / cb - 1.0)

            # Buy new target stocks equally with available cash
            new_buys = [s for s in target_syms if s not in pos]
            if new_buys and cash > 1000.0:
                cur_eq = cash + sum(sh * (op.at[dt, s] if not pd.isna(op.at[dt, s]) else cl.at[dt, s]) for s, (sh, _) in pos.items())
                per_slot = cur_eq / max(len(target_syms), 1)
                for s in new_buys:
                    px = op.at[dt, s]
                    if pd.isna(px) or px <= 0:
                        continue
                    alloc = min(per_slot, cash)
                    if alloc < 500.0:
                        continue
                    fill = px * (1.0 + cost)
                    pos[s] = (alloc / fill, alloc)
                    cash -= alloc
            target_syms = None

        # Mark to market
        day_eq = cash
        for s, (sh, cb) in pos.items():
            cpx = cl.at[dt, s]
            day_eq += sh * (cpx if not pd.isna(cpx) else cb / max(sh, 1e-9))
        eq_vals.append(day_eq)
        if pos:
            in_mkt += 1

        # Rebalance check at EOD (either scheduled rebalance OR immediate regime breakdown exit!)
        is_green = bool(regime.get(dt, False))
        if not is_green and pos:
            # Immediate protective cash-out when XU100 breaks regime!
            target_syms = []
        elif is_green and (i % rebal_days == 0 or not pos):
            c_row = cl.loc[dt]
            e50_row = e50.loc[dt]
            sc_row = score_df.loc[dt]
            r60_row = ret60.loc[dt]
            tlv_row = tlv.loc[dt]
            r14_row = r14.loc[dt]
            liq_cut = tlv_row.quantile(0.25)

            cond = (
                (c_row > e50_row)
                & (tlv_row >= liq_cut)
                & sc_row.notna()
                & (r14_row < 78.0)  # avoid extreme blow-off tops
            )
            if use_abs_mom:
                cond = cond & (r60_row > 0.0)
            valid = sc_row[cond].sort_values(ascending=False)
            target_syms = valid.head(top_k).index.tolist()

    eq = pd.Series(eq_vals, index=dates)
    bench = 100_000.0 * (idx_c.reindex(dates) / idx_c.reindex(dates).iloc[0])
    wr = 100.0 * sum(1 for r in trade_rets if r > 0) / len(trade_rets) if trade_rets else 0.0
    return eq, eval_curve(eq, bench, len(trade_rets), wr, 100.0 * in_mkt / len(dates))


def sim_vcp_breakout_regime_exit(
    panels: dict[str, pd.DataFrame],
    xu100: pd.DataFrame,
    start: str,
    end: str,
    max_pos: int = 5,
    cost: float = 0.0025,
    cash_yield: float = 0.0,
) -> tuple[pd.Series, dict]:
    """Method D: Volatility-Contracted Breakout + Immediate XU100 Regime Exit."""
    dates = xu100.index[(xu100.index >= start) & (xu100.index <= end)]
    idx_c = xu100["Close"]
    regime = idx_c > idx_c.ewm(span=50, adjust=False, min_periods=50).mean()

    cash = 100_000.0
    daily_cash = (1.0 + cash_yield) ** (1.0 / 252.0) - 1.0 if cash_yield > 0 else 0.0
    pos: dict[str, tuple[float, float, float, float, float]] = {}  # sh, epx, stop, hi, cb
    pend_exit: list[str] = []
    pend_entry: list[tuple[str, float]] = []
    eq_vals, trade_rets, in_mkt = [], [], 0

    op, cl, e50, e200 = panels["Open"], panels["Close"], panels["ema50"], panels["ema200"]
    h20, vcr, rs60, at, tlv, r14 = (
        panels["high20_prev"], panels["vcr"], panels["rs60"],
        panels["atr14"], panels["tl_vol20"], panels["rsi14"]
    )

    for dt in dates:
        if daily_cash > 0 and cash > 0:
            cash *= 1.0 + daily_cash

        for s in pend_exit:
            if s not in pos:
                continue
            px = op.at[dt, s]
            if pd.isna(px) or px <= 0:
                continue
            sh, epx, stp, hi, cb = pos.pop(s)
            proc = sh * px * (1.0 - cost)
            cash += proc
            trade_rets.append(proc / cb - 1.0)
        pend_exit = []

        if pend_entry and len(pos) < max_pos:
            cur_eq = cash + sum(sh * (op.at[dt, s] if not pd.isna(op.at[dt, s]) else hi) for s, (sh, _, _, hi, _) in pos.items())
            alloc_t = cur_eq / max_pos
            for s, atr_v in pend_entry:
                if len(pos) >= max_pos or s in pos:
                    continue
                px = op.at[dt, s]
                if pd.isna(px) or px <= 0:
                    continue
                alloc = min(alloc_t, cash)
                if alloc < cur_eq * 0.05:
                    continue
                fill = px * (1.0 + cost)
                cash -= alloc
                pos[s] = (alloc / fill, fill, px - 2.0 * atr_v, px, alloc)
        pend_entry = []

        is_green = bool(regime.get(dt, False))
        day_eq = cash
        for s in list(pos.keys()):
            sh, epx, stp, hi, cb = pos[s]
            cpx = cl.at[dt, s]
            av = at.at[dt, s]
            if pd.isna(cpx):
                day_eq += sh * hi
                continue
            day_eq += sh * cpx
            if cpx > hi:
                hi = cpx
            if not pd.isna(av) and av > 0:
                stp = max(stp, hi - 2.5 * av)
            pos[s] = (sh, epx, stp, hi, cb)
            if cpx < stp or not is_green:
                pend_exit.append(s)
        eq_vals.append(day_eq)
        if pos:
            in_mkt += 1

        if is_green:
            c_row = cl.loc[dt]
            liq_cut = tlv.loc[dt].quantile(0.25)
            cond = (
                (c_row > e50.loc[dt])
                & (e50.loc[dt] > e200.loc[dt])
                & (c_row > h20.loc[dt])
                & (vcr.loc[dt] < 1.05)  # volatility contracted prior to breakout
                & (rs60.loc[dt] > 0.0)
                & (r14.loc[dt] < 72.0)
                & (tlv.loc[dt] >= liq_cut)
                & (at.loc[dt] > 0)
            )
            cands = [s for s in cond[cond].index.tolist() if s not in pos]
            cands.sort(key=lambda s: float(rs60.at[dt, s]), reverse=True)
            pend_entry = [(s, float(at.at[dt, s])) for s in cands]

    eq = pd.Series(eq_vals, index=dates)
    bench = 100_000.0 * (idx_c.reindex(dates) / idx_c.reindex(dates).iloc[0])
    wr = 100.0 * sum(1 for r in trade_rets if r > 0) / len(trade_rets) if trade_rets else 0.0
    return eq, eval_curve(eq, bench, len(trade_rets), wr, 100.0 * in_mkt / len(dates))


def main() -> int:
    xu100 = pd.read_csv(DATA_DIR / "xu100_index.csv", index_col=0, parse_dates=True)
    raw_ohlcv: dict[str, pd.DataFrame] = pd.read_pickle(DATA_DIR / "bist100_ohlcv.pkl")
    panels = prepare_panel(raw_ohlcv, xu100)

    windows = [
        ("2021-2023 (Boğa/Enflasyon)", "2021-01-01", "2023-12-31"),
        ("2024-2026 (Zorlu/Yüksek Faiz)", "2024-01-01", "2026-12-22"),
        ("2021-2026 (Tam 6 Yıl)", "2021-01-01", "2026-12-22"),
    ]

    strategies: list[tuple[str, Callable]] = [
        ("A1: Trend İçi Pullback (RSI2<20, %0 Nakit)", lambda p, x, s, e: sim_pullback_in_uptrend(p, x, s, e, rsi_entry=20.0, rsi_exit=70.0, max_hold=12, cash_yield=0.0)),
        ("A2: Trend İçi Pullback (RSI2<15, %0 Nakit)", lambda p, x, s, e: sim_pullback_in_uptrend(p, x, s, e, rsi_entry=15.0, rsi_exit=75.0, max_hold=15, cash_yield=0.0)),
        ("B1: Risk-Adj Momentum (10g, Top 6, %0 Nakit)", lambda p, x, s, e: sim_momentum_rotation(p, x, s, e, top_k=6, rebal_days=10, regime_ema=50, cash_yield=0.0)),
        ("B2: Risk-Adj Momentum (20g, Top 6, %0 Nakit)", lambda p, x, s, e: sim_momentum_rotation(p, x, s, e, top_k=6, rebal_days=20, regime_ema=50, cash_yield=0.0)),
        ("B3: Risk-Adj Momentum (20g, Top 8, EMA100)", lambda p, x, s, e: sim_momentum_rotation(p, x, s, e, top_k=8, rebal_days=20, regime_ema=100, cash_yield=0.0)),
        ("D1: VCP Kırılım + Rejim Çıkışı (%0 Nakit)", lambda p, x, s, e: sim_vcp_breakout_regime_exit(p, x, s, e, max_pos=5, cash_yield=0.0)),
        ("B2+PPF: Risk-Adj Mom (20g, Nakit=%30 PPF)", lambda p, x, s, e: sim_momentum_rotation(p, x, s, e, top_k=6, rebal_days=20, regime_ema=50, cash_yield=0.30)),
        ("A1+PPF: Pullback (RSI2<20, Nakit=%30 PPF)", lambda p, x, s, e: sim_pullback_in_uptrend(p, x, s, e, rsi_entry=20.0, rsi_exit=70.0, max_hold=12, cash_yield=0.30)),
    ]

    full_curves: dict[str, pd.Series] = {}

    for wname, s_dt, e_dt in windows:
        print(f"\n================ {wname} ({s_dt} -> {e_dt}) ================")
        rows = []
        bench_added = False
        for name, fn in strategies:
            eq, m = fn(panels, xu100, s_dt, e_dt)
            if not bench_added:
                rows.append({
                    "Strateji": "Benchmark: XU100 Al-Tut",
                    "Tot%": m["B_Tot%"],
                    "CAGR%": m["B_CAGR%"],
                    "MaxDD%": m["B_MaxDD%"],
                    "Sharpe": m["B_Sharpe"],
                    "Calmar": round(m["B_CAGR%"] / abs(m["B_MaxDD%"]), 2) if m["B_MaxDD%"] < 0 else 0.0,
                    "Trades": 1,
                    "Win%": 100.0,
                    "Exp%": 100.0,
                })
                bench_added = True
            rows.append({
                "Strateji": name,
                "Tot%": m["Tot%"],
                "CAGR%": m["CAGR%"],
                "MaxDD%": m["MaxDD%"],
                "Sharpe": m["Sharpe"],
                "Calmar": m["Calmar"],
                "Trades": m["Trades"],
                "Win%": m["Win%"],
                "Exp%": m["Exp%"],
            })
            if "Tam 6 Yıl" in wname and "PPF" not in name:
                full_curves[name] = eq
        df_res = pd.DataFrame(rows)
        print(df_res.to_string(index=False))

    # Plot 6-year log-scale comparison (0% cash strategies vs XU100)
    idx_6y = xu100["Close"].loc["2021-01-01":"2026-12-22"]
    bench_6y = 100_000.0 * (idx_6y / idx_6y.iloc[0])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.spines["bottom"].set_color("#334155")
        ax.spines["left"].set_color("#334155")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(color="#334155", alpha=0.35, linestyle="--")

    ax1.plot(bench_6y.index, bench_6y / 1000.0, label="XU100 Al-Tut", color="#94a3b8", linewidth=2.0, linestyle="--")
    ax2.plot(bench_6y.index, ((bench_6y / bench_6y.cummax()) - 1.0) * 100.0, color="#94a3b8", linewidth=1.5, linestyle="--")

    colors = ["#22c55e", "#10b981", "#38bdf8", "#0ea5e9", "#a855f7", "#f97316"]
    for (name, eq), c in zip(full_curves.items(), colors):
        ax1.plot(eq.index, eq / 1000.0, label=name, color=c, linewidth=2.0)
        ax2.plot(eq.index, ((eq / eq.cummax()) - 1.0) * 100.0, color=c, linewidth=1.3)

    ax1.set_yscale("log")
    ax1.set_title("BIST 100 Metot Karşılaştırması (2021–2026, Log Ölçek, %0 Nakit Faizi, %0.50 İşlem Maliyeti)", color="#f8fafc", fontsize=12)
    ax1.set_ylabel("Portföy (Bin TL, Log)", color="#e2e8f0")
    ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    ax2.set_ylabel("Drawdown (%)", color="#e2e8f0")
    ax2.set_xlabel("Tarih", color="#e2e8f0")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "methods_comparison_6y.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved comparison chart to {OUT_DIR / 'methods_comparison_6y.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
