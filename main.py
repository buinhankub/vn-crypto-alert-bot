"""Điểm chạy chính của Bot Cảnh báo Chứng khoán Việt Nam & Crypto 24/7 trên GitHub Actions."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
from typing import Any

import requests

from bot.config import get_now, is_heartbeat_window, is_vn_trading_time, load_config
from bot.crypto_data import fetch_binance_24h_tickers, fetch_binance_klines
from bot.indicators import compute_indicators
from bot.notifier import (
    build_heartbeat_message,
    build_telegram_message,
    send_telegram_message,
)
from bot.signals import (
    CrossMarginAlert,
    SymbolAlert,
    detect_crypto_cross_margin_call,
    detect_vn_cross_margin_call,
    evaluate_symbol_signals,
)
from bot.state import AlertState
from bot.vn_data import fetch_vn_ohlcv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def scan_vn_market(
    config: dict[str, Any], session: requests.Session
) -> tuple[list[SymbolAlert], list[CrossMarginAlert]]:
    vn_cfg = config.get("vn_stock", {})
    watchlist: list[str] = vn_cfg.get("watchlist", [])
    indices: list[str] = vn_cfg.get("indices", ["VNINDEX", "VN30"])
    timeframe: str = str(vn_cfg.get("timeframe", "D"))
    lookback_days: int = int(vn_cfg.get("lookback_days", 120))
    sig_cfg = vn_cfg.get("signals", {})
    cm_cfg = vn_cfg.get("cross_margin_call", {})

    symbol_alerts: list[SymbolAlert] = []
    stock_snapshots: list[dict[str, float]] = []
    index_snapshots: dict[str, dict[str, float]] = {}

    logger.info("Bắt đầu quét Chứng khoán Việt Nam (%d mã + %d chỉ số)...", len(watchlist), len(indices))

    for idx_sym in indices:
        df = fetch_vn_ohlcv(idx_sym, resolution=timeframe, lookback_days=lookback_days, session=session)
        if not df.empty:
            _, snap = evaluate_symbol_signals("VN", idx_sym, df, sig_cfg)
            if snap:
                index_snapshots[idx_sym] = snap
        time.sleep(0.15)

    for sym in watchlist:
        df = fetch_vn_ohlcv(sym, resolution=timeframe, lookback_days=lookback_days, session=session)
        if not df.empty:
            alert, snap = evaluate_symbol_signals("VN", sym, df, sig_cfg)
            if snap:
                stock_snapshots.append(snap)
            if alert:
                symbol_alerts.append(alert)
        time.sleep(0.15)

    cross_alerts: list[CrossMarginAlert] = []
    cm = detect_vn_cross_margin_call(index_snapshots, stock_snapshots, cm_cfg)
    if cm:
        cross_alerts.append(cm)

    logger.info(
        "Hoàn tất quét CKVN: lấy được %d/%d mã | %d tín hiệu 3/3 | %d cảnh báo Call Margin chéo.",
        len(stock_snapshots),
        len(watchlist),
        len(symbol_alerts),
        len(cross_alerts),
    )
    return symbol_alerts, cross_alerts


def scan_crypto_market(
    config: dict[str, Any], session: requests.Session
) -> tuple[list[SymbolAlert], list[CrossMarginAlert]]:
    cr_cfg = config.get("crypto", {})
    watchlist: list[str] = cr_cfg.get("watchlist", [])
    timeframe: str = str(cr_cfg.get("timeframe", "1h"))
    limit: int = int(cr_cfg.get("candle_limit", 120))
    sig_cfg = cr_cfg.get("signals", {})
    cm_cfg = cr_cfg.get("cross_margin_call", {})

    symbol_alerts: list[SymbolAlert] = []
    coin_snapshots: list[dict[str, float]] = []

    logger.info("Bắt đầu quét Crypto Binance 24/7 (%d cặp coin, khung %s)...", len(watchlist), timeframe)
    tickers_24h = fetch_binance_24h_tickers(watchlist, session=session)

    for sym in watchlist:
        df = fetch_binance_klines(sym, interval=timeframe, limit=limit, session=session)
        if not df.empty:
            alert, snap = evaluate_symbol_signals("CRYPTO", sym, df, sig_cfg)
            if snap:
                coin_snapshots.append(snap)
            if alert:
                symbol_alerts.append(alert)
        time.sleep(0.1)

    cross_alerts: list[CrossMarginAlert] = []
    cm = detect_crypto_cross_margin_call(coin_snapshots, tickers_24h, cm_cfg)
    if cm:
        cross_alerts.append(cm)

    logger.info(
        "Hoàn tất quét Crypto: lấy được %d/%d coin | %d tín hiệu 3/3 | %d cảnh báo Call Margin chéo.",
        len(coin_snapshots),
        len(watchlist),
        len(symbol_alerts),
        len(cross_alerts),
    )
    return symbol_alerts, cross_alerts


def run_daily_heartbeat(
    config: dict[str, Any],
    now_vn: datetime,
    session: requests.Session,
    state: AlertState,
    force: bool = False,
    dry_run: bool = False,
) -> bool:
    """Gửi tin nhắn điểm danh hằng ngày lúc 15:10 báo VN-Index, VNMidcap, BTC và trạng thái bot."""
    hb_key = f"DAILY_HEARTBEAT:{now_vn.strftime('%Y-%m-%d')}"
    if not force:
        if not is_heartbeat_window(config, now_vn):
            return True
        if hb_key in state.data:
            logger.info("Đã gửi tin nhắn điểm danh hôm nay (%s), bỏ qua.", hb_key)
            return True

    hb_cfg = config.get("daily_heartbeat", {})
    vn_indices_cfg = hb_cfg.get(
        "vn_indices",
        [{"code": "VNINDEX", "label": "VN-Index"}, {"code": "VNMID", "label": "VNMidcap"}],
    )
    btc_symbol = str(hb_cfg.get("crypto_symbol", "BTCUSDT"))

    vn_items: list[dict[str, Any]] = []
    for item in vn_indices_cfg:
        code = str(item.get("code", "VNINDEX"))
        label = str(item.get("label", code))
        df = fetch_vn_ohlcv(code, resolution="D", lookback_days=120, session=session)
        ind = compute_indicators(df) if not df.empty else None
        if ind is not None and not ind.empty:
            last = ind.iloc[-1]
            vn_items.append(
                {
                    "label": label,
                    "ok": True,
                    "price": float(last["close"]),
                    "pct_change": float(last["pct_change"]) if last["pct_change"] == last["pct_change"] else 0.0,
                    "rsi14": float(last["rsi14"]),
                }
            )
        else:
            vn_items.append({"label": label, "ok": False})
        time.sleep(0.15)

    btc_info: dict[str, Any] = {"ok": False}
    btc_df = fetch_binance_klines(btc_symbol, interval="1h", limit=120, session=session)
    btc_24h = fetch_binance_24h_tickers([btc_symbol], session=session).get(btc_symbol, {})
    btc_ind = compute_indicators(btc_df) if not btc_df.empty else None
    if btc_ind is not None and not btc_ind.empty:
        last_btc = btc_ind.iloc[-1]
        btc_info = {
            "ok": True,
            "price": float(btc_24h.get("lastPrice", last_btc["close"])),
            "pct_24h": float(btc_24h.get("priceChangePercent", last_btc["pct_change"])),
            "rsi14": float(last_btc["rsi14"]),
        }

    vn_count = len(config.get("vn_stock", {}).get("watchlist", []))
    cr_count = len(config.get("crypto", {}).get("watchlist", []))
    msg = build_heartbeat_message(now_vn, vn_items, btc_info, vn_count, cr_count)

    logger.info("Đang gửi tin nhắn điểm danh hằng ngày lúc 15:10...")
    ok = send_telegram_message(msg, dry_run=dry_run)
    if ok and not dry_run:
        state.mark_sent(hb_key)
    return ok


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bot tự động cảnh báo 3/3 Đỉnh/Đáy & Call Margin chéo cho CKVN và Crypto."
    )
    parser.add_argument("--config", default="config.yaml", help="Đường dẫn tới tệp config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Chạy thử, chỉ in log không gửi Telegram")
    parser.add_argument(
        "--force-vn",
        action="store_true",
        help="Ép quét Chứng khoán Việt Nam kể cả khi đang ngoài giờ giao dịch",
    )
    parser.add_argument(
        "--test-telegram",
        action="store_true",
        help="Gửi 1 tin nhắn kiểm tra kết nối Telegram ngay lập tức",
    )
    parser.add_argument(
        "--send-heartbeat",
        action="store_true",
        help="Gửi ngay bản tin điểm danh hằng ngày (VN-Index, VNMidcap, BTC)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    tz_name = config.get("timezone", "Asia/Ho_Chi_Minh")
    now_vn = get_now(tz_name)
    state = AlertState("state/alert_state.json")

    if args.test_telegram:
        msg = (
            f"<b>✅ KẾT NỐI BOT THÀNH CÔNG</b>\n"
            f"Thời gian VN: <i>{now_vn.strftime('%H:%M:%S %d/%m/%Y')}</i>\n"
            f"Bot đã sẵn sàng quét Chứng khoán VN (trong phiên), Crypto Binance (24/7) "
            f"và điểm danh hằng ngày lúc 15:10!"
        )
        ok = send_telegram_message(msg, dry_run=args.dry_run)
        return 0 if ok else 1

    all_symbol_alerts: list[SymbolAlert] = []
    all_cross_alerts: list[CrossMarginAlert] = []
    heartbeat_ok = True

    with requests.Session() as session:
        # 0. Kiểm tra & gửi tin nhắn điểm danh hằng ngày lúc 15:10 (hoặc khi ép gửi thủ công)
        if args.send_heartbeat:
            heartbeat_ok = run_daily_heartbeat(
                config, now_vn, session, state, force=True, dry_run=args.dry_run
            )
            state.save()
            return 0 if heartbeat_ok else 1

        # 1. Quét Chứng khoán VN (chỉ trong giờ giao dịch T2–T6 hoặc khi có --force-vn)
        if config.get("vn_stock", {}).get("enabled", True):
            if args.force_vn or is_vn_trading_time(config, now_vn):
                vn_syms, vn_cm = scan_vn_market(config, session)
                all_symbol_alerts.extend(vn_syms)
                all_cross_alerts.extend(vn_cm)
            else:
                logger.info(
                    "Hiện là %s (ngoài phiên giao dịch CKVN) — bỏ qua CKVN, tiếp tục quét Crypto 24/7.",
                    now_vn.strftime("%H:%M %a"),
                )

        # 2. Quét Crypto Binance 24/7
        if config.get("crypto", {}).get("enabled", True):
            cr_syms, cr_cm = scan_crypto_market(config, session)
            all_symbol_alerts.extend(cr_syms)
            all_cross_alerts.extend(cr_cm)

        # 3. Nếu đang trong khung 15:10–16:30 GMT+7 và hôm nay chưa điểm danh -> gửi điểm danh 1 lần
        heartbeat_ok = run_daily_heartbeat(
            config, now_vn, session, state, force=False, dry_run=args.dry_run
        )

    # 4. Lọc chống spam (Cooldown) cho tín hiệu cảnh báo
    cd_cfg = config.get("cooldown", {})
    sym_cd = int(cd_cfg.get("symbol_alert_minutes", 180))
    cm_cd = int(cd_cfg.get("market_margin_call_minutes", 90))

    fresh_symbols: list[SymbolAlert] = []
    for a in all_symbol_alerts:
        key = f"{a.market}:{a.symbol}:{a.alert_type}"
        if state.can_send(key, sym_cd):
            fresh_symbols.append(a)
        else:
            logger.info("Bỏ qua %s (đang trong thời gian cooldown %d phút).", key, sym_cd)

    fresh_cross: list[CrossMarginAlert] = []
    for c in all_cross_alerts:
        key = f"{c.market}:CROSS_MARGIN_CALL"
        if state.can_send(key, cm_cd):
            fresh_cross.append(c)
        else:
            logger.info("Bỏ qua %s (đang trong thời gian cooldown %d phút).", key, cm_cd)

    # 5. Gửi Telegram nếu có tín hiệu mới
    alerts_ok = True
    if fresh_symbols or fresh_cross:
        message = build_telegram_message(now_vn, fresh_cross, fresh_symbols)
        alerts_ok = send_telegram_message(message, dry_run=args.dry_run)
        if alerts_ok and not args.dry_run:
            for a in fresh_symbols:
                state.mark_sent(f"{a.market}:{a.symbol}:{a.alert_type}")
            for c in fresh_cross:
                state.mark_sent(f"{c.market}:CROSS_MARGIN_CALL")
    else:
        logger.info("Không có mã nào đạt 3/3 Đáy, 3/3 Đỉnh hoặc Call Margin chéo ở phiên quét này.")

    state.save()
    return 0 if (alerts_ok and heartbeat_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
