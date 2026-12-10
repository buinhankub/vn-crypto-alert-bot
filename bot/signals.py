"""Bộ phân tích tín hiệu 3/3 Đáy/Đỉnh, Call Margin chéo (toàn thị trường & cấp doanh nghiệp) và CCQ dưới MA100 tuần."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from bot.indicators import (
    compute_indicators,
    has_bearish_rsi_divergence,
    has_bullish_rsi_divergence,
)


@dataclass
class SymbolAlert:
    market: str           # "VN" hoặc "CRYPTO"
    symbol: str
    alert_type: str       # "BOTTOM_3_3" hoặc "TOP_3_3"
    price: float
    pct_change: float
    rsi14: float
    bb_pct_b: float
    ema20_dist_pct: float
    vol_ratio: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class CrossMarginAlert:
    market: str           # "VN" hoặc "CRYPTO"
    severity: str         # "CAO" hoặc "KHẨN CẤP"
    headline: str
    metrics: list[str] = field(default_factory=list)
    affected_symbols: list[str] = field(default_factory=list)


@dataclass
class CorporateMarginAlert:
    severity: str         # "CAO" hoặc "KHẨN CẤP"
    headline: str
    ecosystems_hit: list[str] = field(default_factory=list)
    cases: list[str] = field(default_factory=list)
    affected_symbols: list[str] = field(default_factory=list)


@dataclass
class FundAlert:
    code: str             # VCBF-BCF, VCBF-MGF, VMEEF
    nav: float
    ma_weeks_val: float
    ma_weeks: int
    diff_pct: float       # % chênh lệch NAV so với MA100 tuần (âm là đang dưới MA100W)
    nav_date: str         # DD/MM/YYYY
    weeks_count: int      # Số tuần dữ liệu thực tế dùng để tính


def evaluate_fund_ma_signal(
    code: str,
    df: pd.DataFrame,
    ma_weeks: int = 100,
) -> tuple[FundAlert | None, dict[str, Any]]:
    """
    Đánh giá 1 Chứng chỉ quỹ mở theo đường trung bình động `ma_weeks` tuần (mặc định 100 tuần).
    - Gộp chuỗi NAV theo tuần giao dịch (cuối mỗi tuần W-FRI) để tính chính xác SMA 100 tuần.
    - Phát FundAlert khi NAV hiện tại < giá trung bình 100 tuần.
    """
    if df is None or df.empty or "date" not in df.columns or "nav" not in df.columns:
        return None, {"code": code, "ok": False}

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["nav"] = pd.to_numeric(work["nav"], errors="coerce")
    work = work.dropna(subset=["date", "nav"]).sort_values("date").reset_index(drop=True)
    if work.empty:
        return None, {"code": code, "ok": False}

    latest_nav = float(work["nav"].iloc[-1])
    latest_date = work["date"].iloc[-1].strftime("%d/%m/%Y")

    weekly = work.set_index("date")["nav"].resample("W-FRI").last().dropna()
    weeks_available = len(weekly)

    if weeks_available < ma_weeks:
        return None, {
            "code": code,
            "ok": True,
            "nav": latest_nav,
            "nav_date": latest_date,
            "ma_weeks": ma_weeks,
            "ma_val": None,
            "diff_pct": None,
            "below_ma": False,
            "weeks_count": weeks_available,
        }

    ma_val = float(weekly.tail(ma_weeks).mean())
    diff_pct = ((latest_nav - ma_val) / ma_val) * 100.0 if ma_val > 0 else 0.0
    below_ma = latest_nav < ma_val

    snapshot: dict[str, Any] = {
        "code": code,
        "ok": True,
        "nav": latest_nav,
        "nav_date": latest_date,
        "ma_weeks": ma_weeks,
        "ma_val": ma_val,
        "diff_pct": diff_pct,
        "below_ma": below_ma,
        "weeks_count": weeks_available,
    }

    if below_ma:
        return (
            FundAlert(
                code=code,
                nav=latest_nav,
                ma_weeks_val=ma_val,
                ma_weeks=ma_weeks,
                diff_pct=diff_pct,
                nav_date=latest_date,
                weeks_count=weeks_available,
            ),
            snapshot,
        )

    return None, snapshot


def _count_consecutive_drops(pct_series: pd.Series, threshold: float) -> int:
    count = 0
    for val in reversed(pct_series.tolist()):
        if pd.isna(val) or float(val) > threshold:
            break
        count += 1
    return count


def evaluate_symbol_signals(
    market: str,
    symbol: str,
    df: pd.DataFrame,
    signal_cfg: dict[str, Any],
) -> tuple[SymbolAlert | None, dict[str, Any] | None]:
    """
    Đánh giá 1 mã cổ phiếu/coin theo bộ 3/3 tiêu chí Vùng Đáy hoặc 3/3 tiêu chí Vùng Đỉnh.
    Trả về (SymbolAlert hoặc None, snapshot số liệu mới nhất để phục vụ quét Call Margin chéo).
    """
    ind = compute_indicators(df)
    if ind.empty:
        return None, None

    last = ind.iloc[-1]
    price = float(last["close"])
    pct_change = float(last["pct_change"]) if pd.notna(last["pct_change"]) else 0.0
    rsi14 = float(last["rsi14"])
    bb_pct_b = float(last["bb_pct_b"]) if pd.notna(last["bb_pct_b"]) else 0.5
    ema20_dist_pct = float(last["ema20_dist_pct"]) if pd.notna(last["ema20_dist_pct"]) else 0.0
    vol_ratio = float(last["vol_ratio"]) if pd.notna(last["vol_ratio"]) else 1.0
    lower_wick = float(last["lower_wick_ratio"])
    upper_wick = float(last["upper_wick_ratio"])

    # Bổ sung thống kê chuỗi rơi sâu phục vụ phát hiện Call Margin chéo cấp doanh nghiệp
    pct_5d = 0.0
    if len(ind) >= 6:
        base_close = float(ind["close"].iloc[-6])
        if base_close > 0:
            pct_5d = ((price - base_close) / base_close) * 100.0
    consec_severe = _count_consecutive_drops(ind["pct_change"], -5.0)
    consec_floor = _count_consecutive_drops(ind["pct_change"], -6.2)

    snapshot: dict[str, Any] = {
        "symbol": symbol,
        "price": price,
        "pct_change": pct_change,
        "pct_change_5d": pct_5d,
        "consecutive_severe_days": consec_severe,
        "consecutive_floor_days": consec_floor,
        "rsi14": rsi14,
        "bb_pct_b": bb_pct_b,
        "ema20_dist_pct": ema20_dist_pct,
        "vol_ratio": vol_ratio,
    }

    # --- KIỂM TRA 3/3 VÙNG ĐÁY (BOTTOM) ---
    b_cfg = signal_cfg.get("bottom", {})
    b_reasons: list[str] = []

    if rsi14 <= float(b_cfg.get("rsi_max", 30.0)):
        b_reasons.append(f"1/3 RSI(14) quá bán sâu ({rsi14:.1f})")

    if bb_pct_b <= float(b_cfg.get("bb_pct_b_max", 0.08)) or ema20_dist_pct <= float(
        b_cfg.get("ema20_discount_pct", -5.0)
    ):
        b_reasons.append(
            f"2/3 Giá chạm đáy BB (%B={bb_pct_b:.2f}, cách EMA20 {ema20_dist_pct:+.1f}%)"
        )

    bull_div = has_bullish_rsi_divergence(ind)
    vol_min = float(b_cfg.get("volume_ratio_min", 1.4))
    wick_min = float(b_cfg.get("min_lower_wick_ratio", 0.30))
    if vol_ratio >= vol_min or lower_wick >= wick_min or bull_div:
        detail = []
        if vol_ratio >= vol_min:
            detail.append(f"Vol bùng nổ {vol_ratio:.2f}x MA20")
        if lower_wick >= wick_min:
            detail.append(f"nến rút chân {lower_wick*100:.0f}%")
        if bull_div:
            detail.append("phân kỳ dương RSI")
        b_reasons.append("3/3 Tín hiệu hấp thụ/đảo chiều: " + ", ".join(detail))

    if len(b_reasons) == 3:
        return (
            SymbolAlert(
                market=market,
                symbol=symbol,
                alert_type="BOTTOM_3_3",
                price=price,
                pct_change=pct_change,
                rsi14=rsi14,
                bb_pct_b=bb_pct_b,
                ema20_dist_pct=ema20_dist_pct,
                vol_ratio=vol_ratio,
                reasons=b_reasons,
            ),
            snapshot,
        )

    # --- KIỂM TRA 3/3 VÙNG ĐỈNH (TOP) ---
    t_cfg = signal_cfg.get("top", {})
    t_reasons: list[str] = []

    if rsi14 >= float(t_cfg.get("rsi_min", 72.0)):
        t_reasons.append(f"1/3 RSI(14) quá mua nóng ({rsi14:.1f})")

    if bb_pct_b >= float(t_cfg.get("bb_pct_b_min", 0.95)) or ema20_dist_pct >= float(
        t_cfg.get("ema20_premium_pct", 6.0)
    ):
        t_reasons.append(
            f"2/3 Giá kéo dãn vùng đỉnh BB (%B={bb_pct_b:.2f}, cách EMA20 {ema20_dist_pct:+.1f}%)"
        )

    bear_div = has_bearish_rsi_divergence(ind)
    t_vol_min = float(t_cfg.get("volume_ratio_min", 1.4))
    t_wick_min = float(t_cfg.get("min_upper_wick_ratio", 0.30))
    if vol_ratio >= t_vol_min or upper_wick >= t_wick_min or bear_div:
        detail = []
        if vol_ratio >= t_vol_min:
            detail.append(f"Vol phân phối {vol_ratio:.2f}x MA20")
        if upper_wick >= t_wick_min:
            detail.append(f"râu nến trên xả {upper_wick*100:.0f}%")
        if bear_div:
            detail.append("phân kỳ âm RSI")
        t_reasons.append("3/3 Áp lực phân phối đỉnh: " + ", ".join(detail))

    if len(t_reasons) == 3:
        return (
            SymbolAlert(
                market=market,
                symbol=symbol,
                alert_type="TOP_3_3",
                price=price,
                pct_change=pct_change,
                rsi14=rsi14,
                bb_pct_b=bb_pct_b,
                ema20_dist_pct=ema20_dist_pct,
                vol_ratio=vol_ratio,
                reasons=t_reasons,
            ),
            snapshot,
        )

    return None, snapshot


def detect_corporate_cross_margin_call(
    stock_snapshots: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> CorporateMarginAlert | None:
    """
    Phát hiện hiện tượng CALL MARGIN CHÉO CẤP DOANH NGHIỆP (giải chấp cổ phiếu cầm cố của lãnh đạo,
    cổ đông lớn, kho margin và hiệu ứng bán chéo lan truyền trong cùng hệ sinh thái doanh nghiệp):
      1. Nhốt sàn tắt thanh khoản ("trắng bên mua"): nằm sàn (<= floor_drop_pct) kèm Vol <= 0.45x MA20.
      2. Giảm sâu / nằm sàn nhiều phiên liên tiếp (>= 2 phiên liên tiếp).
      3. Rơi thốc 5 phiên (<= -14%) kèm thanh khoản xả giải chấp đột biến (>= 2.2x MA20).
      4. Lan truyền hệ sinh thái: >= 2 mã trong cùng 1 hệ sinh thái/nhóm nhạy cầm cố đồng loạt bị giải chấp.
    """
    if not stock_snapshots or not cfg.get("enabled", True):
        return None

    floor_th = float(cfg.get("floor_drop_pct", -6.2))
    severe_th = float(cfg.get("severe_drop_pct", -5.0))
    min_consec = int(cfg.get("min_consecutive_drop_days", 2))
    crash_5d_th = float(cfg.get("five_day_crash_pct", -14.0))
    illiquid_vol_max = float(cfg.get("illiquid_vol_ratio_max", 0.45))
    forced_vol_min = float(cfg.get("forced_sell_vol_ratio_min", 2.2))
    ecosystems: dict[str, list[str]] = cfg.get("ecosystems", {})

    triggered_map: dict[str, dict[str, Any]] = {}
    cases: list[str] = []

    for s in stock_snapshots:
        sym = str(s["symbol"]).upper()
        chg = float(s.get("pct_change", 0.0))
        chg_5d = float(s.get("pct_change_5d", 0.0))
        vol_r = float(s.get("vol_ratio", 1.0))
        consec_sev = int(s.get("consecutive_severe_days", 0))
        consec_flr = int(s.get("consecutive_floor_days", 0))

        tags: list[str] = []
        # Dấu hiệu A: Nhốt sàn tắt thanh khoản (trắng bên mua -> nguy cơ CTCK bán chéo sang mã khác cực cao)
        if chg <= floor_th and vol_r <= illiquid_vol_max:
            tags.append(f"nhốt sàn trắng bên mua (Vol {vol_r:.2f}x MA20)")

        # Dấu hiệu B: Giảm sàn / giảm sâu liên tiếp nhiều phiên
        if consec_flr >= min_consec:
            tags.append(f"nằm sàn {consec_flr} phiên liên tiếp")
        elif consec_sev >= min_consec:
            tags.append(f"giảm sâu {consec_sev} phiên liên tiếp")

        # Dấu hiệu C: Rơi thốc 5 phiên kèm phiên xả giải chấp đột biến
        if chg <= severe_th and chg_5d <= crash_5d_th and vol_r >= forced_vol_min:
            tags.append(f"xả giải chấp mạnh (5 phiên {chg_5d:+.1f}%, Vol {vol_r:.2f}x MA20)")

        if tags:
            triggered_map[sym] = s
            cases.append(f"{sym} ({chg:+.1f}%): " + "; ".join(tags))

    if not triggered_map:
        return None

    # Kiểm tra hiệu ứng lan truyền bán chéo theo từng hệ sinh thái / nhóm nhạy cầm cố
    snap_by_sym = {str(s["symbol"]).upper(): s for s in stock_snapshots}
    ecosystems_hit: list[str] = []
    for eco_name, members in ecosystems.items():
        members_upper = [str(m).upper() for m in members]
        severe_members = [
            m
            for m in members_upper
            if m in snap_by_sym and float(snap_by_sym[m].get("pct_change", 0.0)) <= severe_th
        ]
        # Nếu có ít nhất 1 mã trong hệ sinh thái đạt dấu hiệu giải chấp VÀ >= 2 mã cùng hệ sinh thái rơi sâu
        if len(severe_members) >= 2 and any(m in triggered_map for m in severe_members):
            detail = ", ".join(
                f"{m} ({float(snap_by_sym[m]['pct_change']):+.1f}%)" for m in severe_members
            )
            ecosystems_hit.append(f"{eco_name}: {detail}")

    severity = "KHẨN CẤP" if (ecosystems_hit or len(triggered_map) >= 2) else "CAO"
    headline = (
        f"CALL MARGIN CHÉO CẤP DOANH NGHIỆP — LAN TRUYỀN HỆ SINH THÁI ({len(triggered_map)} mã)"
        if ecosystems_hit
        else f"CẢNH BÁO CALL MARGIN / GIẢI CHẤP CẤP DOANH NGHIỆP ({len(triggered_map)} mã)"
    )

    return CorporateMarginAlert(
        severity=severity,
        headline=headline,
        ecosystems_hit=ecosystems_hit,
        cases=cases[:10],
        affected_symbols=sorted(triggered_map.keys()),
    )


def detect_vn_cross_margin_call(
    index_snapshots: dict[str, dict[str, Any]],
    stock_snapshots: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> CrossMarginAlert | None:
    """Phát hiện hiện tượng Call Margin chéo tràn ngập thị trường Chứng khoán Việt Nam."""
    if not stock_snapshots:
        return None

    idx_drop_th = float(cfg.get("index_drop_pct", -2.2))
    heavy_th = float(cfg.get("heavy_drop_stock_pct", -4.5))
    floor_th = float(cfg.get("near_floor_stock_pct", -6.3))
    min_heavy_breadth = float(cfg.get("min_heavy_drop_breadth_pct", 35.0))
    min_floor_breadth = float(cfg.get("min_near_floor_breadth_pct", 15.0))
    min_vol_ratio = float(cfg.get("min_avg_volume_ratio", 1.35))

    total = len(stock_snapshots)
    heavy_drops = [s for s in stock_snapshots if float(s["pct_change"]) <= heavy_th]
    near_floors = [s for s in stock_snapshots if float(s["pct_change"]) <= floor_th]
    heavy_breadth_pct = (len(heavy_drops) / total) * 100.0
    floor_breadth_pct = (len(near_floors) / total) * 100.0
    avg_vol_ratio = sum(float(s["vol_ratio"]) for s in stock_snapshots) / total

    worst_index_name = ""
    worst_index_drop = 0.0
    for idx_name, snap in index_snapshots.items():
        if float(snap["pct_change"]) < worst_index_drop:
            worst_index_drop = float(snap["pct_change"])
            worst_index_name = idx_name

    index_triggered = worst_index_drop <= idx_drop_th if index_snapshots else False
    breadth_triggered = (
        heavy_breadth_pct >= min_heavy_breadth or floor_breadth_pct >= min_floor_breadth
    )
    volume_triggered = avg_vol_ratio >= min_vol_ratio

    if (index_triggered and breadth_triggered) or (
        floor_breadth_pct >= min_floor_breadth * 1.4 and volume_triggered
    ):
        severity = (
            "KHẨN CẤP"
            if (floor_breadth_pct >= min_floor_breadth and volume_triggered)
            else "CAO"
        )
        metrics = []
        for idx_name, snap in index_snapshots.items():
            metrics.append(
                f"{idx_name}: {float(snap['price']):,.2f} ({float(snap['pct_change']):+.2f}%)"
            )
        metrics.append(
            f"Giảm sâu (≤{heavy_th:.1f}%): {len(heavy_drops)}/{total} mã ({heavy_breadth_pct:.0f}%)"
        )
        metrics.append(
            f"Sàn / Cận sàn (≤{floor_th:.1f}%): {len(near_floors)}/{total} mã ({floor_breadth_pct:.0f}%)"
        )
        metrics.append(f"Thanh khoản bán tháo bình quân: {avg_vol_ratio:.2f}x MA20")

        worst_sorted = sorted(stock_snapshots, key=lambda x: float(x["pct_change"]))[:8]
        affected = [f"{s['symbol']} ({float(s['pct_change']):+.1f}%)" for s in worst_sorted]

        return CrossMarginAlert(
            market="VN",
            severity=severity,
            headline=f"CALL MARGIN CHÉO TRÀN NGẬP CHỨNG KHOÁN VN ({worst_index_name or 'HOSE'} {worst_index_drop:+.2f}%)",
            metrics=metrics,
            affected_symbols=affected,
        )
    return None


def detect_crypto_cross_margin_call(
    coin_snapshots: list[dict[str, Any]],
    tickers_24h: dict[str, dict[str, float]],
    cfg: dict[str, Any],
) -> CrossMarginAlert | None:
    """Phát hiện đợt thanh lý hàng loạt / Call Margin chéo (Liquidation Cascade) trên Crypto Binance."""
    if not coin_snapshots:
        return None

    btc_1h_th = float(cfg.get("btc_1h_drop_pct", -3.0))
    btc_24h_th = float(cfg.get("btc_24h_drop_pct", -6.0))
    alt_24h_th = float(cfg.get("alt_24h_drop_pct", -7.5))
    min_alt_breadth = float(cfg.get("min_alt_dump_breadth_pct", 55.0))
    min_vol_ratio = float(cfg.get("min_avg_volume_ratio", 1.8))

    btc_snap = next((s for s in coin_snapshots if s["symbol"] == "BTCUSDT"), None)
    btc_1h_chg = float(btc_snap["pct_change"]) if btc_snap else 0.0
    btc_24h_chg = float(tickers_24h.get("BTCUSDT", {}).get("priceChangePercent", btc_1h_chg))

    alts = [s for s in coin_snapshots if s["symbol"] != "BTCUSDT"]
    if not alts:
        return None

    dumped_alts = []
    for s in alts:
        sym = str(s["symbol"])
        chg_24h = float(tickers_24h.get(sym, {}).get("priceChangePercent", s["pct_change"]))
        if chg_24h <= alt_24h_th or float(s["pct_change"]) <= btc_1h_th * 1.3:
            dumped_alts.append((sym, chg_24h, float(s["pct_change"])))

    alt_dump_breadth = (len(dumped_alts) / len(alts)) * 100.0
    avg_vol_ratio = sum(float(s["vol_ratio"]) for s in coin_snapshots) / len(coin_snapshots)

    btc_crash = btc_1h_chg <= btc_1h_th or btc_24h_chg <= btc_24h_th
    alt_cascade = alt_dump_breadth >= min_alt_breadth
    vol_surge = avg_vol_ratio >= min_vol_ratio

    if btc_crash and alt_cascade:
        severity = "KHẨN CẤP" if vol_surge else "CAO"
        metrics = [
            f"BTCUSDT: 1h {btc_1h_chg:+.2f}% | 24h {btc_24h_chg:+.2f}%",
            f"Altcoin bị xả mạnh: {len(dumped_alts)}/{len(alts)} mã ({alt_dump_breadth:.0f}%)",
            f"Khối lượng thanh lý bình quân: {avg_vol_ratio:.2f}x MA20",
        ]
        dumped_sorted = sorted(dumped_alts, key=lambda x: x[1])[:8]
        affected = [f"{sym.replace('USDT', '')} ({chg24:+.1f}%/24h)" for sym, chg24, _ in dumped_sorted]

        return CrossMarginAlert(
            market="CRYPTO",
            severity=severity,
            headline=f"THANH LÝ / CALL MARGIN CHÉO CRYPTO (BTC 24h {btc_24h_chg:+.2f}%)",
            metrics=metrics,
            affected_symbols=affected,
        )
    return None
