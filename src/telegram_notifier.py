"""Telegram Bot API formatter and sender for BIST 100 signals."""
from __future__ import annotations

import os
import httpx

from src.signal_engine import SignalReport


def format_telegram_message(report: SignalReport) -> str:
    """Format SignalReport into clean Turkish HTML for Telegram."""
    regime_badge = "🟢 POZİTİF (Hisse Modu)" if report.regime_is_green else "🛡️ DEFANSİF (Nakit / PPF Modu)"
    xu_diff = ((report.xu100_close / report.xu100_ema100) - 1.0) * 100.0

    lines: list[str] = [
        f"📊 <b>BIST 100 Günlük Sinyal Raporu</b> — <code>{report.as_of_date}</code>",
        f"<b>XU100:</b> {report.xu100_close:,.2f} | <b>EMA100:</b> {report.xu100_ema100:,.2f} ({xu_diff:+.2f}%)",
        f"<b>Piyasa Rejimi:</b> {regime_badge}",
    ]

    if report.regime_changed:
        if report.regime_is_green:
            lines.append("🚀 <b>REJİM DEĞİŞTİ:</b> XU100 3 gün onaylı EMA100 üzerine çıktı → <i>Hisse Moduna Geçildi!</i>")
        else:
            lines.append("⚠️ <b>REJİM DEĞİŞTİ:</b> XU100 3 gün onaylı EMA100 altına indi → <i>Nakit / PPF Moduna Geçildi!</i>")

    lines.append("")

    # SELL signals
    if report.sells:
        lines.append("🔴 <b>SAT / STOP SİNYALLERİ (Yarın Açılış)</b>")
        for s in report.sells:
            lines.append(
                f"• <b>{s['symbol']}</b> @ {s['price']:.2f} TL "
                f"(Giriş: {s['entry_price']:.2f} | <b>{s['pnl_pct']:+.2f}%</b>)\n"
                f"  ↳ <i>{s['reason']}</i>"
            )
        lines.append("")

    # BUY signals
    if report.buys:
        lines.append("🟢 <b>YENİ AL SİNYALLERİ (Yarın Açılış, Eşit Ağırlık)</b>")
        for b in report.buys:
            stop_dist = ((b["stop_level"] / b["price"]) - 1.0) * 100.0
            lines.append(
                f"• <b>#{b['rank']} {b['symbol']}</b> @ {b['price']:.2f} TL | "
                f"Stop: {b['stop_level']:.2f} TL ({stop_dist:+.1f}%)\n"
                f"  ↳ Skor: {b['score']:.2f} | 60g: {b['ret60_pct']:+.1f}% | RSI: {b['rsi14']:.0f}"
            )
        lines.append("")

    # Open positions (HOLD)
    if report.holds:
        lines.append(f"📌 <b>AÇIK POZİSYONLAR ({len(report.holds)} Hisse — TUT)</b>")
        for h in report.holds:
            r_txt = f"#{h['rank']}" if h["rank"] else "Liste Dışı"
            lines.append(
                f"• <b>{h['symbol']}</b> {h['price']:.2f} TL ({h['pnl_pct']:+.1f}%) | "
                f"Stop: {h['stop_level']:.2f} | Sıra: {r_txt}"
            )
        lines.append("")
    elif not report.buys and not report.regime_is_green:
        lines.append("🛡️ <i>Aktif hisse pozisyonu yok — Sermaye Nakit / Para Piyasası Fonu (PPF) korumasında.</i>")
        lines.append("")

    # Top momentum radar (compact)
    if report.top_watchlist:
        top_n = report.top_watchlist[:6]
        radar_title = "🔭 <b>Günün Momentum Liderleri (İzleme Listesi)</b>"
        if not report.regime_is_green:
            radar_title += " <i>(Rejim Kırmızı — AL Kapalı)</i>"
        lines.append(radar_title)
        for w in top_n:
            lines.append(
                f"  {w['rank']}. <b>{w['symbol']}</b> {w['close']:.2f} TL "
                f"(Skor: {w['score']:.2f} | 60g: {w['ret60_pct']:+.1f}% | RSI: {w['rsi14']:.0f})"
            )
        lines.append("")

    meta = f"⚙️ Tarama: {report.universe_count} hisse"
    if report.fundamental_count:
        meta += f" | Temel Onaylı: {report.fundamental_count}"
    if report.is_rebalance_day:
        meta += " | 🔄 Rebalance Günü"
    lines.append(f"<i>{meta}</i>")

    if report.errors:
        lines.append(f"⚠️ <i>Uyarı: {'; '.join(report.errors[:2])}</i>")

    return "\n".join(lines)


def send_telegram_message(text: str, bot_token: str | None = None, chat_id: str | None = None) -> dict:
    token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    cid = chat_id or os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not cid:
        raise ValueError("TELEGRAM_BOT_TOKEN ve TELEGRAM_CHAT_ID ortam değişkenleri tanımlı olmalıdır.")

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": cid,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    resp = httpx.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()
