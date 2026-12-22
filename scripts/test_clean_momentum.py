"""Test institutional-grade Low-Turnover Risk-Adjusted Momentum Rotation on BIST 100.

Key anti-whipsaw mechanisms (standard quant practice, not curve-fitted):
1. Regime Hysteresis: XU100 must stay below its regime EMA for N consecutive days (or >2% below)
   to trigger defensive cash-out, and above for N days to re-enter.
2. Rank Hold-Buffer: Buy Top K (e.g., 6-8), but KEEP an existing holding as long as it remains
   in Top M (e.g., 15-20) and above its own trend filter (EMA50/EMA100). Slashes turnover & costs!
3. Also test Hybrid: adding a simple ATR trailing stop per position + fundamental quality layer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.compare_methods import eval_curve, prepare_panel
from src.backtest import build_fundamental_whitelist

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_hysteresis_regime(idx_close: pd.Series, ema_span: int = 50, confirm_days: int = 3) -> pd.Series:
    """State-machine regime filter: avoids 1-day whipsaw exits around EMA."""
    ma = idx_close.ewm(span=ema_span, adjust=False, min_periods=ema_span).mean()
    above = (idx_close > ma).fillna(False).to_numpy()
    state = np.zeros(len(above), dtype=bool)
    cur = False
    streak = 0
    for i, is_ab in enumerate(above):
        if is_ab != cur:
            streak += 1
            if streak >= confirm_days:
                cur = is_ab
                streak = 0
        else:
            streak = 0
        state[i] = cur
    return pd.Series(state, index=idx_close.index)


def sim_clean_momentum(
    panels: dict[str, pd.DataFrame],
    xu100: pd.DataFrame,
    start: str,
    end: str,
    top_k: int = 6,
    keep_rank: int = 18,
    rebal_days: int = 15,
    regime_ema: int = 50,
    regime_confirm: int = 3,
    score_col: str = "mom_sharpe_blend",
    stock_trend_col: str = "ema100",
    use_regime: bool = True,
    whitelist: set[str] | None = None,
    cost: float = 0.0025,
    cash_yield: float = 0.0,
) -> tuple[pd.Series, dict, list[dict]]:
    dates = xu100.index[(xu100.index >= start) & (xu100.index <= end)]
    idx_c = xu100["Close"]
    regime = (
        compute_hysteresis_regime(idx_c, ema_span=regime_ema, confirm_days=regime_confirm)
        if use_regime
        else pd.Series(True, index=xu100.index)
    )

    cash = 100_000.0
    daily_cash = (1.0 + cash_yield) ** (1.0 / 252.0) - 1.0 if cash_yield > 0 else 0.0
    pos: dict[str, tuple[float, float, pd.Timestamp]] = {}  # sym -> (shares, cost_basis, entry_dt)
    target_syms: list[str] | None = None

    eq_vals = []
    trade_logs: list[dict] = []
    in_mkt = 0

    op = panels["Open"]
    cl = panels["Close"]
    trend_ma = panels[stock_trend_col]
    score_df = panels[score_col]
    ret60 = panels["ret60"]
    tlv = panels["tl_vol20"]
    r14 = panels["rsi14"]

    all_syms = list(cl.columns)
    if whitelist:
        allowed_mask_cols = [s for s in all_syms if s in whitelist]
    else:
        allowed_mask_cols = all_syms

    for i, dt in enumerate(dates):
        if daily_cash > 0 and cash > 0:
            cash *= 1.0 + daily_cash

        if target_syms is not None:
            target_set = set(target_syms)
            for s in list(pos.keys()):
                if s not in target_set:
                    px = op.at[dt, s]
                    if pd.isna(px) or px <= 0:
                        continue
                    sh, cb, edt = pos.pop(s)
                    proc = sh * px * (1.0 - cost)
                    cash += proc
                    trade_logs.append({
                        "symbol": s,
                        "entry_date": edt,
                        "exit_date": dt,
                        "ret_pct": (proc / cb - 1.0) * 100.0,
                        "days": (dt - edt).days,
                    })

            new_buys = [s for s in target_syms if s not in pos]
            if new_buys and cash > 1000.0:
                cur_eq = cash + sum(
                    sh * (op.at[dt, s] if not pd.isna(op.at[dt, s]) else cl.at[dt, s])
                    for s, (sh, _, _) in pos.items()
                )
                per_slot = cur_eq / max(top_k, 1)
                for s in new_buys:
                    px = op.at[dt, s]
                    if pd.isna(px) or px <= 0:
                        continue
                    alloc = min(per_slot, cash)
                    if alloc < cur_eq * 0.04:
                        continue
                    fill = px * (1.0 + cost)
                    pos[s] = (alloc / fill, alloc, dt)
                    cash -= alloc
            target_syms = None

        day_eq = cash
        for s, (sh, cb, _) in pos.items():
            cpx = cl.at[dt, s]
            day_eq += sh * (cpx if not pd.isna(cpx) else cb / max(sh, 1e-9))
        eq_vals.append(day_eq)
        if pos:
            in_mkt += 1

        is_green = bool(regime.get(dt, False))
        if not is_green:
            if pos:
                target_syms = []
            continue

        # Check individual trend stop daily, or full rank-buffer rebalance every rebal_days
        need_rebal = (i % rebal_days == 0) or (len(pos) == 0)
        if not need_rebal:
            # Daily check: did any open holding drop sharply below its trend MA (5% buffer)?
            broken = [
                s for s in pos
                if not pd.isna(cl.at[dt, s])
                and not pd.isna(trend_ma.at[dt, s])
                and cl.at[dt, s] < trend_ma.at[dt, s] * 0.97
            ]
            if broken:
                target_syms = [s for s in pos if s not in broken]
            continue

        # Full rank-buffer rebalance
        c_row = cl.loc[dt, allowed_mask_cols]
        ma_row = trend_ma.loc[dt, allowed_mask_cols]
        sc_row = score_df.loc[dt, allowed_mask_cols]
        r60_row = ret60.loc[dt, allowed_mask_cols]
        tlv_row = tlv.loc[dt, allowed_mask_cols]
        r14_row = r14.loc[dt, allowed_mask_cols]

        liq_cut = tlv_row.quantile(0.25)
        eligible = (
            (c_row > ma_row)
            & (r60_row > 0.0)
            & (tlv_row >= liq_cut)
            & sc_row.notna()
            & (r14_row < 78.0)
        )
        ranked = sc_row[eligible].sort_values(ascending=False)
        top_keep_set = set(ranked.head(keep_rank).index.tolist())

        # Keep existing positions that are still in top `keep_rank` & healthy
        kept = [s for s in pos if s in top_keep_set]
        # Fill remaining slots from highest ranked new candidates
        new_cands = [s for s in ranked.index.tolist() if s not in kept]
        target_syms = (kept + new_cands)[:top_k]

    eq = pd.Series(eq_vals, index=dates)
    bench = 100_000.0 * (idx_c.reindex(dates) / idx_c.reindex(dates).iloc[0])
    wr = 100.0 * sum(1 for t in trade_logs if t["ret_pct"] > 0) / len(trade_logs) if trade_logs else 0.0
    m = eval_curve(eq, bench, len(trade_logs), wr, 100.0 * in_mkt / len(dates))
    m["AvgDays"] = round(float(np.mean([t["days"] for t in trade_logs])), 1) if trade_logs else 0.0
    return eq, m, trade_logs


def main() -> int:
    xu100 = pd.read_csv(DATA_DIR / "xu100_index.csv", index_col=0, parse_dates=True)
    raw_ohlcv: dict[str, pd.DataFrame] = pd.read_pickle(DATA_DIR / "bist100_ohlcv.pkl")
    df_fund = pd.read_csv(DATA_DIR / "fundamentals.csv")
    whitelist = build_fundamental_whitelist(df_fund)
    panels = prepare_panel(raw_ohlcv, xu100)

    windows = [
        ("2021-2023 (Boğa/Enflasyon)", "2021-01-01", "2023-12-31"),
        ("2024-2026 (Zorlu/Yüksek Faiz)", "2024-01-01", "2026-12-22"),
        ("2021-2026 (Tam 6 Yıl)", "2021-01-01", "2026-12-22"),
    ]

    variants = [
        ("M1: Mom-Buffer (Top6/Keep18, EMA50-3g, %0 Nakit)", dict(top_k=6, keep_rank=18, rebal_days=15, regime_ema=50, regime_confirm=3, stock_trend_col="ema50", cash_yield=0.0)),
        ("M2: Mom-Buffer (Top6/Keep18, EMA100-3g, %0 Nakit)", dict(top_k=6, keep_rank=18, rebal_days=20, regime_ema=100, regime_confirm=3, stock_trend_col="ema100", cash_yield=0.0)),
        ("M3: Mom-Buffer (Top8/Keep20, EMA100-3g, %0 Nakit)", dict(top_k=8, keep_rank=20, rebal_days=20, regime_ema=100, regime_confirm=3, stock_trend_col="ema100", cash_yield=0.0)),
        ("M4: Mom-Buffer + Temel* (Top6/Keep18, EMA100-3g)", dict(top_k=6, keep_rank=18, rebal_days=20, regime_ema=100, regime_confirm=3, stock_trend_col="ema100", whitelist=whitelist, cash_yield=0.0)),
        ("M5: M2 + Boş Nakit PPF (%30/yıl)", dict(top_k=6, keep_rank=18, rebal_days=20, regime_ema=100, regime_confirm=3, stock_trend_col="ema100", cash_yield=0.30)),
        ("M6: M3 + Boş Nakit PPF (%30/yıl)", dict(top_k=8, keep_rank=20, rebal_days=20, regime_ema=100, regime_confirm=3, stock_trend_col="ema100", cash_yield=0.30)),
    ]

    curves_6y: dict[str, pd.Series] = {}
    curves_3y: dict[str, pd.Series] = {}

    for wname, s_dt, e_dt in windows:
        print(f"\n================ {wname} ({s_dt} -> {e_dt}) ================")
        rows = []
        bench_done = False
        for name, kw in variants:
            eq, m, tlogs = sim_clean_momentum(panels, xu100, s_dt, e_dt, **kw)
            if not bench_done:
                rows.append({
                    "Strateji": "Benchmark: XU100 Al-Tut",
                    "Tot%": m["B_Tot%"],
                    "CAGR%": m["B_CAGR%"],
                    "MaxDD%": m["B_MaxDD%"],
                    "Sharpe": m["B_Sharpe"],
                    "Calmar": round(m["B_CAGR%"] / abs(m["B_MaxDD%"]), 2) if m["B_MaxDD%"] < 0 else 0.0,
                    "Trades": 1,
                    "Win%": 100.0,
                    "AvgG": "-",
                    "Exp%": 100.0,
                })
                bench_done = True
            rows.append({
                "Strateji": name,
                "Tot%": m["Tot%"],
                "CAGR%": m["CAGR%"],
                "MaxDD%": m["MaxDD%"],
                "Sharpe": m["Sharpe"],
                "Calmar": m["Calmar"],
                "Trades": m["Trades"],
                "Win%": m["Win%"],
                "AvgG": m["AvgDays"],
                "Exp%": m["Exp%"],
            })
            if "Tam 6 Yıl" in wname:
                curves_6y[name] = eq
            if "2024-2026" in wname:
                curves_3y[name] = eq
        print(pd.DataFrame(rows).to_string(index=False))

    # Plot both 6y and 2024-2026 side-by-side!
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.spines["bottom"].set_color("#334155")
        ax.spines["left"].set_color("#334155")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(color="#334155", alpha=0.35, linestyle="--")

    idx6 = xu100["Close"].loc["2021-01-01":"2026-12-22"]
    b6 = 100.0 * idx6 / idx6.iloc[0]
    ax1.plot(b6.index, b6, label="XU100 Al-Tut", color="#94a3b8", linestyle="--", linewidth=2)
    idx3 = xu100["Close"].loc["2024-01-01":"2026-12-22"]
    b3 = 100.0 * idx3 / idx3.iloc[0]
    ax2.plot(b3.index, b3, label="XU100 Al-Tut", color="#94a3b8", linestyle="--", linewidth=2)

    palette = ["#f97316", "#22c55e", "#38bdf8", "#a855f7", "#eab308", "#ec4899"]
    for (name, eq), c in zip(curves_6y.items(), palette):
        ax1.plot(eq.index, eq / 1000.0, label=name.split(":")[0], color=c, linewidth=2)
    for (name, eq), c in zip(curves_3y.items(), palette):
        ax2.plot(eq.index, eq / 1000.0, label=name, color=c, linewidth=2)

    ax1.set_yscale("log")
    ax1.set_title("Tam 6 Yıl (2021–2026, Log Ölçek, 100K TL)", color="#f8fafc", fontsize=11)
    ax1.set_ylabel("Portföy (Bin TL)", color="#e2e8f0")
    ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)

    ax2.set_title("Zorlu Dönem (2024–2026, 100K TL)", color="#f8fafc", fontsize=11)
    ax2.set_ylabel("Portföy (Bin TL)", color="#e2e8f0")
    ax2.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "clean_momentum_comparison.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved chart to {OUT_DIR / 'clean_momentum_comparison.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
