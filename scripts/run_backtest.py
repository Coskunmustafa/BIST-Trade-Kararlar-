"""Run BIST 100 Hybrid Swing Trade backtest benchmarks and generate plots."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest import (
    BacktestOutput,
    StrategyConfig,
    build_fundamental_whitelist,
    run_portfolio_backtest,
)
from src.indicators import enrich_stock_df

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def yearly_returns(curve: pd.Series) -> dict[int, float]:
    out: dict[int, float] = {}
    for yr, grp in curve.groupby(curve.index.year):
        if len(grp) >= 2:
            out[int(yr)] = ((grp.iloc[-1] / grp.iloc[0]) - 1.0) * 100.0
    return out


def plot_results(results: list[BacktestOutput], save_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.spines["bottom"].set_color("#334155")
        ax.spines["left"].set_color("#334155")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(color="#334155", alpha=0.35, linestyle="--")

    bench = results[0].benchmark_curve
    ax1.plot(bench.index, bench / 1000.0, label="XU100 Al-Tut (Benchmark)", color="#94a3b8", linewidth=2.0, linestyle="--")
    bench_dd = ((bench / bench.cummax()) - 1.0) * 100.0
    ax2.plot(bench_dd.index, bench_dd, label="XU100 Drawdown", color="#94a3b8", linewidth=1.5, linestyle="--")

    palette = ["#f97316", "#22c55e", "#38bdf8", "#a855f7", "#eab308"]
    for res, color in zip(results, palette):
        eq = res.equity_curve
        ax1.plot(eq.index, eq / 1000.0, label=res.config.name, color=color, linewidth=2.1)
        dd = ((eq / eq.cummax()) - 1.0) * 100.0
        ax2.plot(dd.index, dd, label=res.config.name, color=color, linewidth=1.4)

    ax1.set_title("BIST 100 Hibrit Swing Stratejisi vs XU100 (100K TL Başlangıç, %0.50 Gidiş-Dönüş Maliyet)", color="#f8fafc", fontsize=13, pad=12)
    ax1.set_ylabel("Portföy Değeri (Bin TL)", color="#e2e8f0")
    ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)

    ax2.set_ylabel("Maks. Düşüş / Drawdown (%)", color="#e2e8f0")
    ax2.set_xlabel("Tarih", color="#e2e8f0")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> int:
    print("Loading cached BIST 100 dataset...")
    xu100 = pd.read_csv(DATA_DIR / "xu100_index.csv", index_col=0, parse_dates=True)
    raw_ohlcv: dict[str, pd.DataFrame] = pd.read_pickle(DATA_DIR / "bist100_ohlcv.pkl")
    fund_path = DATA_DIR / "fundamentals.csv"
    df_fund = pd.read_csv(fund_path) if fund_path.exists() else pd.DataFrame()

    print(f"Loaded XU100 ({len(xu100)} days: {xu100.index.min().date()} -> {xu100.index.max().date()}) and {len(raw_ohlcv)} stocks.")

    whitelist = build_fundamental_whitelist(df_fund)
    print(f"Fundamental quality whitelist size: {len(whitelist)} / {len(raw_ohlcv)}")

    print("Computing vectorized indicators...")
    enriched: dict[str, pd.DataFrame] = {}
    for sym, df in raw_ohlcv.items():
        if len(df) >= 80:
            enriched[sym] = enrich_stock_df(df, xu100["Close"])

    # Determine a clean ~3-year test window after indicator warmup (min 200 days after index start)
    idx_start = xu100.index.min()
    idx_end = xu100.index.max()
    three_yr_start = max(idx_start + pd.Timedelta(days=120), idx_end - pd.DateOffset(years=3))
    start_str = str(three_yr_start.date())
    print(f"Backtest window: {start_str} -> {idx_end.date()}")

    configs = [
        StrategyConfig(
            name="V1: Sadece Teknik (Filtresiz)",
            use_regime_filter=False,
            use_fundamental_filter=False,
            use_rs_filter=False,
            min_adx=20.0,
            rsi_min=50.0,
            rsi_max=70.0,
            rvol_min=1.5,
            atr_init_stop=2.0,
            atr_trail_stop=2.5,
            exit_on_st_flip=True,
            max_positions=5,
        ),
        StrategyConfig(
            name="V2: Rejim + RS (Sıfır Look-Ahead)",
            use_regime_filter=True,
            regime_mode="close_above_slow",
            use_fundamental_filter=False,
            use_rs_filter=True,
            rs_min=0.0,
            min_adx=20.0,
            rsi_min=50.0,
            rsi_max=70.0,
            rvol_min=1.5,
            atr_init_stop=2.0,
            atr_trail_stop=2.5,
            exit_on_st_flip=True,
            max_positions=5,
        ),
        StrategyConfig(
            name="V3: 4-Katman Hibrit (+Temel*)",
            use_regime_filter=True,
            regime_mode="close_above_slow",
            use_fundamental_filter=True,
            use_rs_filter=True,
            rs_min=0.0,
            min_adx=20.0,
            rsi_min=50.0,
            rsi_max=70.0,
            rvol_min=1.5,
            atr_init_stop=2.0,
            atr_trail_stop=2.5,
            exit_on_st_flip=True,
            max_positions=5,
        ),
        StrategyConfig(
            name="V4: Rejim+RS Geniş Stop (3.5x ATR)",
            use_regime_filter=True,
            regime_mode="close_above_slow",
            use_fundamental_filter=False,
            use_rs_filter=True,
            rs_min=0.0,
            min_adx=18.0,
            rsi_min=50.0,
            rsi_max=75.0,
            rvol_min=1.3,
            atr_init_stop=2.5,
            atr_trail_stop=3.5,
            exit_on_st_flip=False,
            max_positions=6,
        ),
        StrategyConfig(
            name="V5: V4 + Boş Nakit PPF (%35/yıl)",
            use_regime_filter=True,
            regime_mode="close_above_slow",
            use_fundamental_filter=False,
            use_rs_filter=True,
            rs_min=0.0,
            min_adx=18.0,
            rsi_min=50.0,
            rsi_max=75.0,
            rvol_min=1.3,
            atr_init_stop=2.5,
            atr_trail_stop=3.5,
            exit_on_st_flip=False,
            max_positions=6,
            cash_annual_yield=0.35,
        ),
    ]

    results: list[BacktestOutput] = []
    summary_rows = []
    for cfg in configs:
        res = run_portfolio_backtest(
            stocks=enriched,
            xu100=xu100,
            cfg=cfg,
            start_date=start_str,
            fundamental_whitelist=whitelist,
            initial_capital=100_000.0,
        )
        results.append(res)
        m = res.metrics
        summary_rows.append(
            {
                "Strateji": cfg.name,
                "Toplam Getiri (%)": round(m["total_return_pct"], 2),
                "Yıllık (CAGR %)": round(m["cagr_pct"], 2),
                "Max DD (%)": round(m["max_dd_pct"], 2),
                "Sharpe": round(m["sharpe"], 2),
                "Calmar": round(m["calmar"], 2),
                "İşlem": m["n_trades"],
                "Win Rate (%)": round(m["win_rate_pct"], 1),
                "Profit Factor": round(m["profit_factor"], 2),
                "Ort. Gün": round(m["avg_hold_days"], 1),
                "Piyasada (%)": round(m["exposure_pct"], 1),
            }
        )

    bench_m = results[0].metrics
    summary_rows.insert(
        0,
        {
            "Strateji": "Benchmark: XU100 Al-Tut",
            "Toplam Getiri (%)": round(bench_m["bench_return_pct"], 2),
            "Yıllık (CAGR %)": round(bench_m["bench_cagr_pct"], 2),
            "Max DD (%)": round(bench_m["bench_max_dd_pct"], 2),
            "Sharpe": round(
                float(
                    (252**0.5)
                    * results[0].benchmark_curve.pct_change().dropna().mean()
                    / results[0].benchmark_curve.pct_change().dropna().std()
                ),
                2,
            ),
            "Calmar": round(
                bench_m["bench_cagr_pct"] / abs(bench_m["bench_max_dd_pct"])
                if bench_m["bench_max_dd_pct"] < 0
                else 0.0,
                2,
            ),
            "İşlem": 1,
            "Win Rate (%)": 100.0 if bench_m["bench_return_pct"] > 0 else 0.0,
            "Profit Factor": 0.0,
            "Ort. Gün": (results[0].benchmark_curve.index[-1] - results[0].benchmark_curve.index[0]).days,
            "Piyasada (%)": 100.0,
        },
    )

    df_summary = pd.DataFrame(summary_rows)
    print("\n=== BACKTEST SUMMARY ===")
    print(df_summary.to_string(index=False))

    print("\n=== YEARLY RETURNS (%) ===")
    yr_table = {"XU100": yearly_returns(results[0].benchmark_curve)}
    for res in results:
        yr_table[res.config.name] = yearly_returns(res.equity_curve)
    df_yr = pd.DataFrame(yr_table).T.round(2)
    print(df_yr.to_string())

    # Save artifacts
    df_summary.to_csv(OUT_DIR / "summary.csv", index=False)
    df_yr.to_csv(OUT_DIR / "yearly_returns.csv")
    plot_results(results, OUT_DIR / "equity_curve.png")

    # Save trade log of V2 and V4 for inspection
    for res in results:
        if "V2:" in res.config.name or "V4:" in res.config.name:
            tag = "v2" if "V2:" in res.config.name else "v4"
            tdf = pd.DataFrame([t.__dict__ for t in res.trades])
            tdf.to_csv(OUT_DIR / f"trades_{tag}.csv", index=False)

    # Print sample of last 10 trades of V4
    v4_res = [r for r in results if "V4:" in r.config.name][0]
    print(f"\n=== V4 LAST 10 CLOSED TRADES (out of {len(v4_res.trades)}) ===")
    for t in v4_res.trades[-10:]:
        print(
            f"  {t.symbol:6s} | {t.entry_date.date()} -> {t.exit_date.date()} "
            f"({t.holding_days:3d}g) | {t.return_pct*100:+6.2f}% | {t.exit_reason}"
        )

    print(f"\nSaved plot to {OUT_DIR / 'equity_curve.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
