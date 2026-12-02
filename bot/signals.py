"""Bộ phân tích tín hiệu 3/3 Vùng Đáy, 3/3 Vùng Đỉnh, Call Margin Chéo và CCQ dưới MA100 tuần."""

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
class FundAlert:
    code: str             # VCBF-BCF, VCBF-MGF, VMEEF
    nav: float
    ma_weeks_val: float
    ma_weeks: int
    diff_pct: float       # % chênh lệch NAV so với MA100 tuần (âm là đang dưới MA100W)
    nav_date: str         # YYYY-MM-DD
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

    # Chuẩn hóa về khung tuần (giá đóng cửa cuối tuần W-FRI) để tính MA100 tuần chuẩn xác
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


def evaluate_symbol_signals(
    market: str,
    symbol: str,
    df: pd.DataFrame,
    signal_cfg: dict[str, Any],
) -> tuple[SymbolAlert | None, dict[str, float] | None]:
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

    snapshot = {
        "symbol": symbol,
        "price": price,
        "pct_change": pct_change,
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


def detect_vn_cross_margin_call(
    index_snapshots: dict[str, dict[str, float]],
    stock_snapshots: list[dict[str, float]],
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
    heavy_drops = [s for s in stock_snapshots if s["pct_change"] <= heavy_th]
    near_floors = [s for s in stock_snapshots if s["pct_change"] <= floor_th]
    heavy_breadth_pct = (len(heavy_drops) / total) * 100.0
    floor_breadth_pct = (len(near_floors) / total) * 100.0
    avg_vol_ratio = sum(s["vol_ratio"] for s in stock_snapshots) / total

    worst_index_name = ""
    worst_index_drop = 0.0
    for idx_name, snap in index_snapshots.items():
        if snap["pct_change"] < worst_index_drop:
            worst_index_drop = snap["pct_change"]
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
                f"{idx_name}: {snap['price']:,.2f} ({snap['pct_change']:+.2f}%)"
            )
        metrics.append(
            f"Giảm sâu (≤{heavy_th:.1f}%): {len(heavy_drops)}/{total} mã ({heavy_breadth_pct:.0f}%)"
        )
        metrics.append(
            f"Sàn / Cận sàn (≤{floor_th:.1f}%): {len(near_floors)}/{total} mã ({floor_breadth_pct:.0f}%)"
        )
        metrics.append(f"Thanh khoản bán tháo bình quân: {avg_vol_ratio:.2f}x MA20")

        worst_sorted = sorted(stock_snapshots, key=lambda x: x["pct_change"])[:8]
        affected = [f"{s['symbol']} ({s['pct_change']:+.1f}%)" for s in worst_sorted]

        return CrossMarginAlert(
            market="VN",
            severity=severity,
            headline=f"CALL MARGIN CHÉO TRÀN NGẬP CHỨNG KHOÁN VN ({worst_index_name or 'HOSE'} {worst_index_drop:+.2f}%)",
            metrics=metrics,
            affected_symbols=affected,
        )
    return None


def detect_crypto_cross_margin_call(
    coin_snapshots: list[dict[str, float]],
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
    btc_1h_chg = btc_snap["pct_change"] if btc_snap else 0.0
    btc_24h_chg = tickers_24h.get("BTCUSDT", {}).get("priceChangePercent", btc_1h_chg)

    alts = [s for s in coin_snapshots if s["symbol"] != "BTCUSDT"]
    if not alts:
        return None

    dumped_alts = []
    for s in alts:
        sym = s["symbol"]
        chg_24h = tickers_24h.get(sym, {}).get("priceChangePercent", s["pct_change"])
        if chg_24h <= alt_24h_th or s["pct_change"] <= btc_1h_th * 1.3:
            dumped_alts.append((sym, chg_24h, s["pct_change"]))

    alt_dump_breadth = (len(dumped_alts) / len(alts)) * 100.0
    avg_vol_ratio = sum(s["vol_ratio"] for s in coin_snapshots) / len(coin_snapshots)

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
