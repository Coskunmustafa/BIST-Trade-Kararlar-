"""CLI entrypoint for GitHub Actions & local daily BIST 100 Telegram signals."""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.signal_engine import LiveConfig, load_state, run_daily_scan, save_state
from src.telegram_notifier import format_telegram_message, send_telegram_message

STATE_PATH = ROOT / "state" / "portfolio_state.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="BIST 100 Daily Telegram Signal Bot")
    parser.add_argument("--dry-run", action="store_true", help="Print Telegram message without sending or saving state")
    parser.add_argument("--force", action="store_true", help="Run even if today's date was already processed")
    parser.add_argument("--use-cache", action="store_true", help="Use local data/ cache instead of live fetch")
    parser.add_argument(
        "--notify-mode",
        choices=["always", "signals_only"],
        default=os.environ.get("NOTIFY_MODE", "always"),
        help="'always' sends daily summary; 'signals_only' sends only on trades/regime shifts/Fridays",
    )
    args = parser.parse_args()

    cache_dir = (ROOT / "data") if args.use_cache else None
    cfg = LiveConfig()

    prev_state = load_state(STATE_PATH)
    report, new_state = run_daily_scan(STATE_PATH, cfg=cfg, use_cached_data_dir=cache_dir)

    if not args.force and not args.dry_run and prev_state.get("last_run_date") == report.as_of_date:
        print(f"Already processed {report.as_of_date}. Use --force to re-send.")
        return 0

    msg = format_telegram_message(report)
    print("\n================ TELEGRAM MESSAGE PREVIEW ================")
    print(msg)
    print("==========================================================\n")

    has_action = bool(report.buys or report.sells or report.regime_changed)
    is_friday = dt.date.fromisoformat(report.as_of_date).weekday() == 4
    should_send = (args.notify_mode == "always") or has_action or is_friday

    if args.dry_run:
        print("[DRY-RUN] Message not sent and state not modified.")
        return 0

    if should_send:
        res = send_telegram_message(msg)
        print(f"Telegram message sent successfully (message_id={res.get('result', {}).get('message_id')}).")
    else:
        print("No trade/regime action today and NOTIFY_MODE=signals_only; skipped Telegram push.")

    save_state(STATE_PATH, new_state)
    print(f"Updated state saved to {STATE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
