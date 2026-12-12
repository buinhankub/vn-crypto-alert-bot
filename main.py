"""Điểm chạy chính của Bot Cảnh báo Trung & Dài hạn (Khung Tuần 1W & Khung Tháng 1M) trên GitHub Actions."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
from typing import Any

import pandas as pd
import requests

from bot.config import get_now, is_heartbeat_window, is_vn_trading_time, load_config
from bot.crypto_data import fetch_binance_24h_tickers, fetch_binance_klines
from bot.fund_data import (
    fetch_fmarket_fund_catalog,
    fetch_fund_nav_history,
    normalize_fund_code,
)
from bot.indicators import compute_indicators, resample_ohlcv
from bot.notifier import (
    build_heartbeat_message,
    build_telegram_message,
    send_telegram_message,
)
from bot.signals import (
    CorporateMarginAlert,
    CrossMarginAlert,
    FundAlert,
    MarketStageStatus,
    SymbolAlert,
    detect_corporate_cross_margin_call,
    detect_crypto_cross_margin_call,
    detect_vn_cross_margin_call,
    evaluate_fund_ma_signal,
    evaluate_symbol_signals,
    evaluate_vn_market_stages,
)
from bot.state import AlertState
from bot.vn_data import fetch_vn_ohlcv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _get_tf_signal_cfg(section_cfg: dict[str, Any], tf: str) -> dict[str, Any]:
    tf_upper = tf.strip().upper()
    if tf_upper == "1M":
        return section_cfg.get("signals_monthly", section_cfg.get("signals", {}))
    return section_cfg.get("signals_weekly", section_cfg.get("signals", {}))


def scan_vn_market(
    config: dict[str, Any], session: requests.Session, now_vn: datetime | None = None
) -> tuple[
    list[SymbolAlert],
    list[CrossMarginAlert],
    list[CorporateMarginAlert],
    MarketStageStatus,
]:
    vn_cfg = config.get("vn_stock", {})
    watchlist: list[str] = vn_cfg.get("watchlist", [])
    indices: list[str] = vn_cfg.get("indices", ["VNINDEX", "VN30"])
    timeframe: str = str(vn_cfg.get("timeframe", "D"))
    lookback_days: int = int(vn_cfg.get("lookback_days", 2200))
    signal_tfs: list[str] = vn_cfg.get("signal_timeframes", ["1W", "1M"])
    cm_cfg = vn_cfg.get("cross_margin_call", {})
    corp_cfg = vn_cfg.get("corporate_cross_margin", {})
    stage_cfg = vn_cfg.get("market_stages", {})

    symbol_alerts: list[SymbolAlert] = []
    stock_snapshots: list[dict[str, Any]] = []
    index_snapshots: dict[str, dict[str, Any]] = {}
    vnindex_df: pd.DataFrame = pd.DataFrame()

    logger.info(
        "Bắt đầu quét Chứng khoán VN (%d mã + %d chỉ số | khung 3/3: %s)...",
        len(watchlist),
        len(indices),
        ", ".join(signal_tfs),
    )

    for idx_sym in indices:
        df_daily = fetch_vn_ohlcv(idx_sym, resolution=timeframe, lookback_days=lookback_days, session=session)
        if not df_daily.empty:
            if idx_sym.upper() == "VNINDEX":
                vnindex_df = df_daily
            _, snap = evaluate_symbol_signals("VN", idx_sym, df_daily, {})
            if snap:
                index_snapshots[idx_sym] = snap
        time.sleep(0.15)

    for sym in watchlist:
        df_daily = fetch_vn_ohlcv(sym, resolution=timeframe, lookback_days=lookback_days, session=session)
        if not df_daily.empty:
            # 1. Lấy snapshot nến ngày để đo Call Margin chéo toàn TT, cấp DN và độ rộng Nấc 0-3
            _, daily_snap = evaluate_symbol_signals("VN", sym, df_daily, {})
            if daily_snap:
                stock_snapshots.append(daily_snap)

            # 2. Chấm 3/3 Đáy & 3/3 Đỉnh trên các khung Trung & Dài hạn (1W Tuần, 1M Tháng)
            for tf in signal_tfs:
                df_tf = resample_ohlcv(df_daily, tf)
                if not df_tf.empty:
                    tf_sig_cfg = _get_tf_signal_cfg(vn_cfg, tf)
                    alert, _ = evaluate_symbol_signals("VN", sym, df_tf, tf_sig_cfg, timeframe=tf.upper())
                    if alert:
                        symbol_alerts.append(alert)
        time.sleep(0.15)

    cross_alerts: list[CrossMarginAlert] = []
    cm = detect_vn_cross_margin_call(index_snapshots, stock_snapshots, cm_cfg)
    if cm:
        cross_alerts.append(cm)

    corporate_alerts: list[CorporateMarginAlert] = []
    corp = detect_corporate_cross_margin_call(stock_snapshots, corp_cfg)
    if corp:
        corporate_alerts.append(corp)

    stage_status = evaluate_vn_market_stages(vnindex_df, stock_snapshots, stage_cfg, now_vn=now_vn)

    logger.info(
        "Hoàn tất quét CKVN: lấy được %d/%d mã | %d tín hiệu 3/3 (1W/1M) | Nấc Mua %d / Bán %d | %d Call Margin TT | %d Call Margin DN.",
        len(stock_snapshots),
        len(watchlist),
        len(symbol_alerts),
        stage_status.buy_stage,
        stage_status.sell_stage,
        len(cross_alerts),
        len(corporate_alerts),
    )
    return symbol_alerts, cross_alerts, corporate_alerts, stage_status


def scan_crypto_market(
    config: dict[str, Any], session: requests.Session
) -> tuple[list[SymbolAlert], list[CrossMarginAlert]]:
    cr_cfg = config.get("crypto", {})
    watchlist: list[str] = cr_cfg.get("watchlist", [])
    signal_tfs: list[str] = cr_cfg.get("signal_timeframes", ["1W", "1M"])
    weekly_limit: int = int(cr_cfg.get("weekly_candle_limit", 120))
    monthly_limit: int = int(cr_cfg.get("monthly_candle_limit", 80))
    cm_cfg = cr_cfg.get("cross_margin_call", {})

    symbol_alerts: list[SymbolAlert] = []
    coin_snapshots: list[dict[str, Any]] = []

    logger.info(
        "Bắt đầu quét Crypto Binance 24/7 (%d coin | khung 3/3: %s)...",
        len(watchlist),
        ", ".join(signal_tfs),
    )
    tickers_24h = fetch_binance_24h_tickers(watchlist, session=session)

    for sym in watchlist:
        weekly_snap: dict[str, Any] | None = None
        for tf in signal_tfs:
            tf_upper = tf.strip().upper()
            binance_interval = "1M" if tf_upper == "1M" else "1w"
            limit = monthly_limit if tf_upper == "1M" else weekly_limit
            df_tf = fetch_binance_klines(sym, interval=binance_interval, limit=limit, session=session)
            if not df_tf.empty:
                tf_sig_cfg = _get_tf_signal_cfg(cr_cfg, tf_upper)
                alert, snap = evaluate_symbol_signals("CRYPTO", sym, df_tf, tf_sig_cfg, timeframe=tf_upper)
                if tf_upper == "1W" and snap:
                    weekly_snap = snap
                if alert:
                    symbol_alerts.append(alert)
            time.sleep(0.08)

        if weekly_snap:
            coin_snapshots.append(weekly_snap)

    cross_alerts: list[CrossMarginAlert] = []
    cm = detect_crypto_cross_margin_call(coin_snapshots, tickers_24h, cm_cfg)
    if cm:
        cross_alerts.append(cm)

    logger.info(
        "Hoàn tất quét Crypto: lấy được %d/%d coin | %d tín hiệu 3/3 (1W/1M) | %d cảnh báo Call Margin chéo.",
        len(coin_snapshots),
        len(watchlist),
        len(symbol_alerts),
        len(cross_alerts),
    )
    return symbol_alerts, cross_alerts


def scan_mutual_funds(
    config: dict[str, Any], session: requests.Session
) -> tuple[list[FundAlert], list[dict[str, Any]]]:
    """Quét NAV lịch sử của các CCQ mở (VCBF-BCF, VCBF-MGF, VMEEF...) và kiểm tra MA100 tuần."""
    mf_cfg = config.get("mutual_funds", {})
    watchlist: list[str] = mf_cfg.get("watchlist", [])
    ma_weeks: int = int(mf_cfg.get("ma_weeks", 100))

    if not watchlist:
        return [], []

    logger.info("Bắt đầu quét %d Chứng chỉ quỹ mở (so với MA%d tuần)...", len(watchlist), ma_weeks)
    catalog = fetch_fmarket_fund_catalog(session=session)
    alerts: list[FundAlert] = []
    snapshots: list[dict[str, Any]] = []

    for raw_code in watchlist:
        norm_code = normalize_fund_code(raw_code)
        df = fetch_fund_nav_history(norm_code, catalog=catalog, session=session)
        alert, snap = evaluate_fund_ma_signal(norm_code, df, ma_weeks=ma_weeks)
        snapshots.append(snap)
        if alert:
            alerts.append(alert)
        time.sleep(0.15)

    ok_count = sum(1 for s in snapshots if s.get("ok"))
    logger.info(
        "Hoàn tất quét CCQ: lấy được %d/%d quỹ | %d quỹ đang dưới MA%d tuần.",
        ok_count,
        len(watchlist),
        len(alerts),
        ma_weeks,
    )
    return alerts, snapshots


def run_daily_heartbeat(
    config: dict[str, Any],
    now_vn: datetime,
    session: requests.Session,
    state: AlertState,
    fund_snapshots: list[dict[str, Any]] | None = None,
    stage_status: MarketStageStatus | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> bool:
    """Gửi tin nhắn điểm danh hằng ngày lúc 15:10 báo VN-Index, VNMidcap (RSI Tuần), Nấc 0-3, BTC (RSI Tuần) & CCQ."""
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
    vnindex_df: pd.DataFrame = pd.DataFrame()
    for item in vn_indices_cfg:
        code = str(item.get("code", "VNINDEX"))
        label = str(item.get("label", code))
        df_daily = fetch_vn_ohlcv(code, resolution="D", lookback_days=600, session=session)
        if code.upper() == "VNINDEX" and not df_daily.empty:
            vnindex_df = df_daily
        ind_d = compute_indicators(df_daily) if not df_daily.empty else None
        df_w = resample_ohlcv(df_daily, "1W") if not df_daily.empty else pd.DataFrame()
        ind_w = compute_indicators(df_w) if not df_w.empty else None
        if ind_d is not None and not ind_d.empty:
            last = ind_d.iloc[-1]
            rsi_1w = float(ind_w.iloc[-1]["rsi14"]) if (ind_w is not None and not ind_w.empty) else float(last["rsi14"])
            vn_items.append(
                {
                    "label": label,
                    "ok": True,
                    "price": float(last["close"]),
                    "pct_change": float(last["pct_change"]) if last["pct_change"] == last["pct_change"] else 0.0,
                    "rsi14": float(last["rsi14"]),
                    "rsi_1w": rsi_1w,
                }
            )
        else:
            vn_items.append({"label": label, "ok": False})
        time.sleep(0.15)

    if stage_status is None:
        stage_cfg = config.get("vn_stock", {}).get("market_stages", {})
        stage_status = evaluate_vn_market_stages(vnindex_df, [], stage_cfg, now_vn=now_vn)

    btc_info: dict[str, Any] = {"ok": False}
    btc_df_w = fetch_binance_klines(btc_symbol, interval="1w", limit=120, session=session)
    btc_24h = fetch_binance_24h_tickers([btc_symbol], session=session).get(btc_symbol, {})
    btc_ind_w = compute_indicators(btc_df_w) if not btc_df_w.empty else None
    if btc_ind_w is not None and not btc_ind_w.empty:
        last_btc = btc_ind_w.iloc[-1]
        btc_info = {
            "ok": True,
            "price": float(btc_24h.get("lastPrice", last_btc["close"])),
            "pct_24h": float(btc_24h.get("priceChangePercent", last_btc["pct_change"])),
            "rsi14": float(last_btc["rsi14"]),
        }

    if fund_snapshots is None and config.get("mutual_funds", {}).get("enabled", True):
        _, fund_snapshots = scan_mutual_funds(config, session)

    vn_count = len(config.get("vn_stock", {}).get("watchlist", []))
    cr_count = len(config.get("crypto", {}).get("watchlist", []))
    msg = build_heartbeat_message(
        now_vn,
        vn_items,
        btc_info,
        vn_count,
        cr_count,
        fund_items=fund_snapshots,
        stage_status=stage_status,
    )

    logger.info("Đang gửi tin nhắn điểm danh hằng ngày lúc 15:10...")
    ok = send_telegram_message(msg, dry_run=dry_run)
    if ok and not dry_run:
        state.mark_sent(hb_key)
    return ok


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bot cảnh báo Trung & Dài hạn (1W/1M): 3/3 Đỉnh/Đáy, Nấc 0-3, Call Margin & CCQ."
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
        help="Gửi ngay bản tin điểm danh hằng ngày (VN-Index, VNMidcap, Nấc 0-3, BTC & CCQ)",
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
            f"<b>✅ KẾT NỐI BOT THÀNH CÔNG (TRUNG &amp; DÀI HẠN 1W/1M)</b>\n"
            f"Thời gian VN: <i>{now_vn.strftime('%H:%M:%S %d/%m/%Y')}</i>\n"
            f"Bot đã sẵn sàng quét 3/3 Đỉnh/Đáy khung Tuần (1W) &amp; Tháng (1M) cho CKVN và Crypto, "
            f"Nấc 0–3, Call Margin chéo, CCQ và điểm danh 15:10!"
        )
        ok = send_telegram_message(msg, dry_run=args.dry_run)
        return 0 if ok else 1

    all_symbol_alerts: list[SymbolAlert] = []
    all_cross_alerts: list[CrossMarginAlert] = []
    all_corporate_alerts: list[CorporateMarginAlert] = []
    all_fund_alerts: list[FundAlert] = []
    fund_snapshots: list[dict[str, Any]] | None = None
    stage_status: MarketStageStatus | None = None
    heartbeat_ok = True

    with requests.Session() as session:
        if args.send_heartbeat:
            heartbeat_ok = run_daily_heartbeat(
                config, now_vn, session, state, force=True, dry_run=args.dry_run
            )
            state.save()
            return 0 if heartbeat_ok else 1

        # 1. Quét Chứng khoán VN (trong giờ giao dịch T2–T6 hoặc khi có --force-vn)
        if config.get("vn_stock", {}).get("enabled", True):
            if args.force_vn or is_vn_trading_time(config, now_vn):
                vn_syms, vn_cm, vn_corp, stage_status = scan_vn_market(config, session, now_vn=now_vn)
                all_symbol_alerts.extend(vn_syms)
                all_cross_alerts.extend(vn_cm)
                all_corporate_alerts.extend(vn_corp)
            else:
                logger.info(
                    "Hiện là %s (ngoài phiên giao dịch CKVN) — bỏ qua CKVN, tiếp tục quét Crypto & CCQ.",
                    now_vn.strftime("%H:%M %a"),
                )

        # 2. Quét Crypto Binance 24/7 (Khung Tuần 1W & Khung Tháng 1M)
        if config.get("crypto", {}).get("enabled", True):
            cr_syms, cr_cm = scan_crypto_market(config, session)
            all_symbol_alerts.extend(cr_syms)
            all_cross_alerts.extend(cr_cm)

        # 3. Quét Chứng chỉ quỹ mở (VCBF-BCF, VCBF-MGF, VMEEF...)
        if config.get("mutual_funds", {}).get("enabled", True):
            fund_alerts, fund_snapshots = scan_mutual_funds(config, session)
            all_fund_alerts.extend(fund_alerts)

        # 4. Nếu đang trong khung 15:10–16:30 GMT+7 và hôm nay chưa điểm danh -> gửi điểm danh 1 lần
        heartbeat_ok = run_daily_heartbeat(
            config,
            now_vn,
            session,
            state,
            fund_snapshots=fund_snapshots,
            stage_status=stage_status,
            force=False,
            dry_run=args.dry_run,
        )

    # 5. Lọc chống spam (Cooldown riêng theo khung Tuần 24h / Tháng 72h)
    cd_cfg = config.get("cooldown", {})
    weekly_cd = int(cd_cfg.get("weekly_symbol_alert_minutes", cd_cfg.get("symbol_alert_minutes", 1440)))
    monthly_cd = int(cd_cfg.get("monthly_symbol_alert_minutes", 4320))
    cm_cd = int(cd_cfg.get("market_margin_call_minutes", 120))
    corp_cd = int(cd_cfg.get("corporate_margin_call_minutes", 180))
    stage_cd = int(cd_cfg.get("market_stage_minutes", 180))
    fund_cd = int(cd_cfg.get("fund_alert_minutes", 1440))

    fresh_symbols: list[SymbolAlert] = []
    for a in all_symbol_alerts:
        tf_tag = a.timeframe.upper()
        cd_mins = monthly_cd if tf_tag == "1M" else weekly_cd
        key = f"{a.market}:{a.symbol}:{tf_tag}:{a.alert_type}"
        if state.can_send(key, cd_mins):
            fresh_symbols.append(a)
        else:
            logger.info("Bỏ qua %s (đang trong thời gian cooldown %d phút).", key, cd_mins)

    fresh_cross: list[CrossMarginAlert] = []
    for c in all_cross_alerts:
        key = f"{c.market}:CROSS_MARGIN_CALL"
        if state.can_send(key, cm_cd):
            fresh_cross.append(c)
        else:
            logger.info("Bỏ qua %s (đang trong thời gian cooldown %d phút).", key, cm_cd)

    fresh_corporate: list[CorporateMarginAlert] = []
    for corp in all_corporate_alerts:
        key = "VN:CORPORATE_CROSS_MARGIN:" + ",".join(corp.affected_symbols[:5])
        if state.can_send(key, corp_cd):
            fresh_corporate.append(corp)
        else:
            logger.info("Bỏ qua %s (đang trong thời gian cooldown %d phút).", key, corp_cd)

    fresh_stage: MarketStageStatus | None = None
    stage_key = ""
    if stage_status and stage_status.has_active_signal:
        stage_key = f"VN:MARKET_STAGE:B{stage_status.buy_stage}:S{stage_status.sell_stage}"
        if state.can_send(stage_key, stage_cd):
            fresh_stage = stage_status
        else:
            logger.info("Bỏ qua %s (đang trong thời gian cooldown %d phút).", stage_key, stage_cd)

    fresh_funds: list[FundAlert] = []
    for fa in all_fund_alerts:
        key = f"FUND:{fa.code}:BELOW_MA{fa.ma_weeks}W"
        if state.can_send(key, fund_cd):
            fresh_funds.append(fa)
        else:
            logger.info("Bỏ qua %s (đang trong thời gian cooldown %d phút).", key, fund_cd)

    # 6. Gửi Telegram nếu có tín hiệu mới
    alerts_ok = True
    if fresh_symbols or fresh_cross or fresh_corporate or fresh_stage or fresh_funds:
        message = build_telegram_message(
            now_vn,
            fresh_cross,
            fresh_symbols,
            fund_alerts=fresh_funds,
            corporate_alerts=fresh_corporate,
            stage_status=fresh_stage,
        )
        alerts_ok = send_telegram_message(message, dry_run=args.dry_run)
        if alerts_ok and not args.dry_run:
            for a in fresh_symbols:
                state.mark_sent(f"{a.market}:{a.symbol}:{a.timeframe.upper()}:{a.alert_type}")
            for c in fresh_cross:
                state.mark_sent(f"{c.market}:CROSS_MARGIN_CALL")
            for corp in fresh_corporate:
                state.mark_sent("VN:CORPORATE_CROSS_MARGIN:" + ",".join(corp.affected_symbols[:5]))
            if fresh_stage and stage_key:
                state.mark_sent(stage_key)
            for fa in fresh_funds:
                state.mark_sent(f"FUND:{fa.code}:BELOW_MA{fa.ma_weeks}W")
    else:
        logger.info("Không có tín hiệu cảnh báo mới ở phiên quét này.")

    state.save()
    return 0 if (alerts_ok and heartbeat_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
