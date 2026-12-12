"""Định dạng và gửi thông báo cảnh báo & điểm danh hằng ngày về Telegram trên iPhone/Android."""

from __future__ import annotations

import html
import logging
import os
from datetime import datetime
from typing import Any

import requests

from bot.signals import (
    CorporateMarginAlert,
    CrossMarginAlert,
    FundAlert,
    MarketStageStatus,
    SymbolAlert,
)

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
    fund_items: list[dict[str, Any]] | None = None,
    stage_status: MarketStageStatus | None = None,
) -> str:
    """Tạo bản tin điểm danh hằng ngày lúc 15:10 báo VN-Index, VNMidcap, Nấc thị trường (0->3), BTC & CCQ."""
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
                    f"({chg:+.2f}%) | RSI(1W): {float(item.get('rsi_1w', item['rsi14'])):.1f}"
                )
            else:
                lines.append(f"• ⚠️ <b>{label}</b>: tạm không lấy được dữ liệu từ API")
    else:
        lines.append("• ⚠️ Chưa có dữ liệu chỉ số VN")

    # Hiển thị Nấc thị trường (0 -> 3) trong mọi bản tin điểm danh
    st = stage_status or MarketStageStatus()
    lines.append("")
    lines.append("<b>🎯 Trạng thái Nấc thị trường VN-Index (0 → 3):</b>")
    if st.buy_stage == 0 and st.sell_stage == 0:
        lines.append("• ⚪ <b>Nấc 0</b> — Thị trường bình thường, chưa kích hoạt nấc Mua hay Bán.")
    else:
        if st.buy_stage > 0:
            lines.append(f"• 🟢 <b>MUA — {html.escape(st.buy_name)}</b>")
            lines.append(f"   👉 Khuyến cáo: <b>{html.escape(st.buy_action)}</b>")
            for r in st.buy_reasons:
                lines.append(f"   ✓ {html.escape(r)}")
        else:
            lines.append("• ⚪ <b>Chiều Mua:</b> Nấc 0 (Quan sát)")

        if st.sell_stage > 0:
            lines.append(f"• 🔴 <b>BÁN — {html.escape(st.sell_name)}</b>")
            lines.append(f"   👉 Khuyến cáo: <b>{html.escape(st.sell_action)}</b>")
            for r in st.sell_reasons:
                lines.append(f"   ✓ {html.escape(r)}")
        else:
            lines.append("• ⚪ <b>Chiều Bán:</b> Nấc 0 (Bình thường)")

    if fund_items:
        ma_label = int(fund_items[0].get("ma_weeks", 100))
        lines.append("")
        lines.append(f"<b>🏦 Chứng chỉ quỹ mở (so với MA{ma_label} tuần):</b>")
        for f in fund_items:
            code = html.escape(str(f["code"]))
            w = int(f.get("ma_weeks", ma_label))
            if not f.get("ok"):
                lines.append(f"• ⚠️ <b>{code}</b>: tạm không lấy được NAV từ Fmarket")
            elif f.get("ma_val") is None:
                lines.append(
                    f"• ℹ️ <b>{code}</b>: NAV <b>{float(f['nav']):,.2f}đ</b> "
                    f"(mới có {f.get('weeks_count', 0)}/{w} tuần dữ liệu)"
                )
            else:
                below = bool(f.get("below_ma"))
                badge = f"🔔 <b>DƯỚI MA{w}W</b>" if below else f"✅ Trên MA{w}W"
                lines.append(
                    f"• <b>{code}</b>: <b>{float(f['nav']):,.2f}đ</b> "
                    f"| MA{w}W: {float(f['ma_val']):,.2f}đ ({float(f['diff_pct']):+.2f}%) — {badge}"
                )

    lines.append("")
    lines.append("<b>🪙 Thị trường Crypto (Binance 24/7):</b>")
    if btc_info and btc_info.get("ok"):
        chg24 = float(btc_info["pct_24h"])
        arrow = "🟢" if chg24 > 0 else "🔴" if chg24 < 0 else "🟡"
        lines.append(
            f"• {arrow} <b>BTC/USDT</b>: <b>${float(btc_info['price']):,.2f}</b> "
            f"({chg24:+.2f}% / 24h) | RSI(1W): {float(btc_info['rsi14']):.1f}"
        )
    else:
        lines.append("• ⚠️ <b>BTC/USDT</b>: tạm không lấy được dữ liệu từ Binance")

    fund_count = len(fund_items) if fund_items else 0
    lines.append("")
    lines.append(
        f"📡 <i>Đang giám sát {vn_watch_count} mã CKVN (Nấc 0–3, 3/3 Đỉnh/Đáy, Call Margin toàn TT &amp; cấp DN), "
        f"{crypto_watch_count} coin Crypto &amp; {fund_count} CCQ mở.</i>"
    )
    return "\n".join(lines)


def build_telegram_message(
    now_vn: datetime,
    cross_margin_alerts: list[CrossMarginAlert],
    symbol_alerts: list[SymbolAlert],
    fund_alerts: list[FundAlert] | None = None,
    corporate_alerts: list[CorporateMarginAlert] | None = None,
    stage_status: MarketStageStatus | None = None,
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

    # 2. Cảnh báo Call Margin chéo CẤP DOANH NGHIỆP
    if corporate_alerts:
        for corp in corporate_alerts:
            icon = "🏢🚨" if corp.severity == "KHẨN CẤP" else "🏢⚠️"
            lines.append("")
            lines.append(f"{icon} <b>[{corp.severity}] {html.escape(corp.headline)}</b>")
            if corp.ecosystems_hit:
                lines.append("<b>⚠️ Hệ sinh thái / Nhóm bị bán chéo lan truyền:</b>")
                for eco in corp.ecosystems_hit:
                    lines.append(f"• {html.escape(eco)}")
            lines.append("<b>Chi tiết mã chịu áp lực giải chấp cấp doanh nghiệp:</b>")
            for case in corp.cases:
                lines.append(f"• {html.escape(case)}")
            lines.append(
                "<i>→ Lưu ý rủi ro CTCK bán giải chấp chéo sang cổ phiếu cơ bản/trụ khác khi mã chính mất thanh khoản.</i>"
            )

    # 3. Cảnh báo Nấc Mua / Nấc Bán thị trường VN-Index (Nấc 1 -> Nấc 3)
    if stage_status and stage_status.has_active_signal:
        lines.append("")
        lines.append(
            f"🎯 <b>CẢNH BÁO NẤC THỊ TRƯỜNG VN-INDEX</b> "
            f"({stage_status.vnindex_close:,.2f} | {stage_status.vnindex_pct:+.2f}%)"
        )
        if stage_status.buy_stage > 0:
            lines.append(f"🟢 <b>TÍN HIỆU MUA — {html.escape(stage_status.buy_name)}</b>")
            lines.append(f"👉 <b>Khuyến cáo:</b> {html.escape(stage_status.buy_action)}")
            for r in stage_status.buy_reasons:
                lines.append(f"• {html.escape(r)}")
        if stage_status.sell_stage > 0:
            lines.append(f"🔴 <b>TÍN HIỆU BÁN — {html.escape(stage_status.sell_name)}</b>")
            lines.append(f"👉 <b>Khuyến cáo:</b> {html.escape(stage_status.sell_action)}")
            for r in stage_status.sell_reasons:
                lines.append(f"• {html.escape(r)}")

    # 4. Cảnh báo Chứng chỉ quỹ mở dưới giá trung bình N tuần
    if fund_alerts:
        ma_w = fund_alerts[0].ma_weeks
        lines.append("")
        lines.append(f"🏦 <b>CCQ ĐANG DƯỚI GIÁ TRUNG BÌNH {ma_w} TUẦN ({len(fund_alerts)} quỹ)</b>")
        for fa in fund_alerts:
            lines.append(
                f"• <b>{html.escape(fa.code)}</b> — NAV: <b>{fa.nav:,.2f}đ</b> (ngày {html.escape(fa.nav_date)})"
            )
            lines.append(
                f"   MA{fa.ma_weeks} tuần: <b>{fa.ma_weeks_val:,.2f}đ</b> | "
                f"Chiết khấu: <b>{fa.diff_pct:+.2f}%</b> dưới MA{fa.ma_weeks}W"
            )

    # 5. Nhóm tín hiệu 3/3 Đáy & 3/3 Đỉnh từng mã
    bottoms = [a for a in symbol_alerts if a.alert_type == "BOTTOM_3_3"]
    tops = [a for a in symbol_alerts if a.alert_type == "TOP_3_3"]

    if bottoms:
        lines.append("")
        lines.append(f"🟢 <b>TÍN HIỆU 3/3 VÙNG ĐÁY ({len(bottoms)} mã)</b>")
        for a in bottoms:
            tag = "🇻🇳 CKVN" if a.market == "VN" else "🪙 CRYPTO"
            tf_label = "Tuần 1W" if a.timeframe.upper() == "1W" else "Tháng 1M" if a.timeframe.upper() == "1M" else a.timeframe
            p_str = _format_price(a.market, a.price)
            lines.append(
                f"• <b>{html.escape(a.symbol)}</b> ({tag} | <b>{tf_label}</b>) — Giá: <b>{p_str}</b> ({a.pct_change:+.2f}%)"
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
            tf_label = "Tuần 1W" if a.timeframe.upper() == "1W" else "Tháng 1M" if a.timeframe.upper() == "1M" else a.timeframe
            p_str = _format_price(a.market, a.price)
            lines.append(
                f"• <b>{html.escape(a.symbol)}</b> ({tag} | <b>{tf_label}</b>) — Giá: <b>{p_str}</b> ({a.pct_change:+.2f}%)"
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
