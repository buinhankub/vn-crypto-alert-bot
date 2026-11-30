"""Định dạng và gửi thông báo cảnh báo & điểm danh hằng ngày về Telegram trên iPhone/Android."""

from __future__ import annotations

import html
import logging
import os
from datetime import datetime
from typing import Any

import requests

from bot.signals import CrossMarginAlert, SymbolAlert

logger = logging.getLogger(__name__)

TELEGRAM_MAX_LEN = 4000


def _format_price(market: str, price: float) -> str:
    if market == "VN":
        return f"{price:,.2f}"
    if price >= 1000:
        return f"${price:,.2f}"
    if price >= 1:
        return f"${price:,.4f}"
    return f"${price:.6f}"


def build_heartbeat_message(
    now_vn: datetime,
    vn_items: list[dict[str, Any]],
    btc_info: dict[str, Any] | None,
    vn_watch_count: int,
    crypto_watch_count: int,
) -> str:
    """Tạo bản tin điểm danh hằng ngày lúc 15:10 báo VN-Index, VNMidcap, BTC và trạng thái bot."""
    ts_str = now_vn.strftime("%H:%M %d/%m/%Y (GMT+7)")
    lines: list[str] = [
        f"<b>💚 ĐIỂM DANH BOT HÀNG NGÀY</b> | <i>{ts_str}</i>",
        "Bot đang chạy ngầm 24/7 trên GitHub Actions hoàn toàn bình thường.",
        "",
        "<b>🇻🇳 Chứng khoán Việt Nam (phiên gần nhất):</b>",
    ]

    if vn_items:
        for item in vn_items:
            label = html.escape(str(item["label"]))
            if item.get("ok"):
                chg = float(item["pct_change"])
                arrow = "🟢" if chg > 0 else "🔴" if chg < 0 else "🟡"
                lines.append(
                    f"• {arrow} <b>{label}</b>: <b>{float(item['price']):,.2f}</b> "
                    f"({chg:+.2f}%) | RSI(14): {float(item['rsi14']):.1f}"
                )
            else:
                lines.append(f"• ⚠️ <b>{label}</b>: tạm không lấy được dữ liệu từ API")
    else:
        lines.append("• ⚠️ Chưa có dữ liệu chỉ số VN")

    lines.append("")
    lines.append("<b>🪙 Thị trường Crypto (Binance 24/7):</b>")
    if btc_info and btc_info.get("ok"):
        chg24 = float(btc_info["pct_24h"])
        arrow = "🟢" if chg24 > 0 else "🔴" if chg24 < 0 else "🟡"
        lines.append(
            f"• {arrow} <b>BTC/USDT</b>: <b>${float(btc_info['price']):,.2f}</b> "
            f"({chg24:+.2f}% / 24h) | RSI(1h): {float(btc_info['rsi14']):.1f}"
        )
    else:
        lines.append("• ⚠️ <b>BTC/USDT</b>: tạm không lấy được dữ liệu từ Binance")

    lines.append("")
    lines.append(
        f"📡 <i>Đang giám sát {vn_watch_count} mã CKVN &amp; {crypto_watch_count} coin Crypto "
        f"(tự báo ngay khi có 3/3 Đỉnh, 3/3 Đáy hoặc Call Margin chéo).</i>"
    )
    return "\n".join(lines)


def build_telegram_message(
    now_vn: datetime,
    cross_margin_alerts: list[CrossMarginAlert],
    symbol_alerts: list[SymbolAlert],
) -> str:
    """Tạo nội dung HTML gọn gàng, dễ đọc nhanh trên thông báo đẩy điện thoại."""
    ts_str = now_vn.strftime("%H:%M %d/%m/%Y (GMT+7)")
    lines: list[str] = [f"<b>📡 CẢNH BÁO THỊ TRƯỜNG TỰ ĐỘNG</b> | <i>{ts_str}</i>"]

    # 1. Ưu tiên cao nhất: Call Margin chéo toàn thị trường
    for cm in cross_margin_alerts:
        icon = "🚨🚨" if cm.severity == "KHẨN CẤP" else "⚠️"
        lines.append("")
        lines.append(f"{icon} <b>[{cm.severity}] {html.escape(cm.headline)}</b>")
        for m in cm.metrics:
            lines.append(f"• {html.escape(m)}")
        if cm.affected_symbols:
            lines.append(f"• <b>Giảm mạnh nhất:</b> {html.escape(', '.join(cm.affected_symbols))}")

    # 2. Nhóm tín hiệu 3/3 Đáy & 3/3 Đỉnh
    bottoms = [a for a in symbol_alerts if a.alert_type == "BOTTOM_3_3"]
    tops = [a for a in symbol_alerts if a.alert_type == "TOP_3_3"]

    if bottoms:
        lines.append("")
        lines.append(f"🟢 <b>TÍN HIỆU 3/3 VÙNG ĐÁY ({len(bottoms)} mã)</b>")
        for a in bottoms:
            tag = "🇻🇳 CKVN" if a.market == "VN" else "🪙 CRYPTO"
            p_str = _format_price(a.market, a.price)
            lines.append(
                f"• <b>{html.escape(a.symbol)}</b> ({tag}) — Giá: <b>{p_str}</b> ({a.pct_change:+.2f}%)"
            )
            lines.append(
                f"   RSI: {a.rsi14:.1f} | BB %B: {a.bb_pct_b:.2f} | Vol: {a.vol_ratio:.2f}x MA20"
            )
            for r in a.reasons:
                lines.append(f"   ✓ {html.escape(r)}")

    if tops:
        lines.append("")
        lines.append(f"🔴 <b>TÍN HIỆU 3/3 VÙNG ĐỈNH ({len(tops)} mã)</b>")
        for a in tops:
            tag = "🇻🇳 CKVN" if a.market == "VN" else "🪙 CRYPTO"
            p_str = _format_price(a.market, a.price)
            lines.append(
                f"• <b>{html.escape(a.symbol)}</b> ({tag}) — Giá: <b>{p_str}</b> ({a.pct_change:+.2f}%)"
            )
            lines.append(
                f"   RSI: {a.rsi14:.1f} | BB %B: {a.bb_pct_b:.2f} | Vol: {a.vol_ratio:.2f}x MA20"
            )
            for r in a.reasons:
                lines.append(f"   ✓ {html.escape(r)}")

    lines.append("")
    lines.append("<i>⚠️ Tín hiệu định lượng tự động tham khảo — không phải khuyến nghị đầu tư.</i>")
    return "\n".join(lines)


def _split_chunks(text: str, max_len: int = TELEGRAM_MAX_LEN) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if cur_len + len(line) > max_len and current:
            chunks.append("".join(current).strip())
            current = [line]
            cur_len = len(line)
        else:
            current.append(line)
            cur_len += len(line)
    if current:
        chunks.append("".join(current).strip())
    return chunks


def send_telegram_message(
    text: str,
    bot_token: str | None = None,
    chat_id: str | None = None,
    dry_run: bool = False,
) -> bool:
    """Gửi tin nhắn HTML tới Telegram Bot API (hỗ trợ tự động chia nhỏ nếu quá 4096 ký tự)."""
    if dry_run:
        logger.info("[DRY-RUN] Nội dung sẽ gửi Telegram:\n%s", text)
        return True

    token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    target_chat = chat_id or os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    if not token or not target_chat:
        logger.error(
            "Thiếu TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHAT_ID trong biến môi trường / GitHub Secrets."
        )
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    all_ok = True
    for chunk in _split_chunks(text):
        try:
            resp = requests.post(
                url,
                json={
                    "chat_id": target_chat,
                    "text": chunk,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=15,
            )
            resp.raise_for_status()
        except Exception as exc:
            logger.error("Gửi tin nhắn Telegram thất bại: %s", exc)
            all_ok = False
    return all_ok
