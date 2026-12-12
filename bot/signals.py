"""Bộ phân tích tín hiệu 3/3 Đáy/Đỉnh, Phân tầng Nấc 0-3 Mua/Bán, Call Margin chéo và CCQ dưới MA100 tuần."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time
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
    timeframe: str = "1W" # "1W" (Tuần) hoặc "1M" (Tháng)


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
    diff_pct: float       # % chênh lệch NAV so với MA100 tuần
    nav_date: str         # DD/MM/YYYY
    weeks_count: int      # Số tuần dữ liệu thực tế dùng để tính


@dataclass
class MarketStageStatus:
    """Trạng thái phân tầng thị trường VN-Index theo 4 nấc (0 -> 3) cho cả Mua Đáy và Bán Đỉnh."""
    buy_stage: int = 0
    buy_name: str = "Nấc 0 — Quan sát"
    buy_action: str = "Giữ kỷ luật tiền mặt, chờ tín hiệu tạo đáy rõ ràng"
    buy_reasons: list[str] = field(default_factory=list)

    sell_stage: int = 0
    sell_name: str = "Nấc 0 — Bình thường"
    sell_action: str = "Chưa có tín hiệu phân phối tạo đỉnh"
    sell_reasons: list[str] = field(default_factory=list)

    vnindex_close: float = 0.0
    vnindex_pct: float = 0.0
    vnindex_rsi14: float = 50.0
    vnindex_vol_ratio: float = 1.0

    @property
    def has_active_signal(self) -> bool:
        return self.buy_stage > 0 or self.sell_stage > 0


def _can_evaluate_low_volume_stage(now_vn: datetime | None, eval_after_str: str = "14:15") -> bool:
    """
    Tránh báo giả 'thanh khoản cạn cung' lúc buổi sáng/đầu chiều khi nến ngày chưa khớp đủ thời lượng.
    Chỉ cho phép đánh giá tín hiệu cạn cung (Nấc 2) khi:
      - Không nằm trong giờ giao dịch trước `eval_after_str` (tức là từ 14:15 trở đi trong ngày T2-T6,
        hoặc ngoài giờ giao dịch / cuối tuần khi nến ngày đã chốt sổ hoàn chỉnh).
    """
    if now_vn is None:
        return True
    if now_vn.weekday() >= 5:
        return True
    h_str, m_str = eval_after_str.strip().split(":")
    eval_after = time(int(h_str), int(m_str))
    cur_t = now_vn.time()
    # Nếu đang trong giờ giao dịch từ 09:00 đến trước 14:15 -> nến ngày đang chạy dở, vol thấp là ảo!
    if time(9, 0) <= cur_t < eval_after:
        return False
    return True


def evaluate_vn_market_stages(
    vnindex_df: pd.DataFrame,
    stock_snapshots: list[dict[str, Any]],
    cfg: dict[str, Any],
    now_vn: datetime | None = None,
) -> MarketStageStatus:
    """
    Xác định VN-Index đang ở nấc nào (0 -> 3) cho cả chiều MUA TẠO ĐÁY và BÁN TẠO ĐỈNH:
      - MUA Nấc 1 (30% vốn): Sau nhịp rơi sâu (>=6% từ đỉnh 20 phiên hoặc RSI<=36), Wash-out rút chân + Vol nổ.
      - MUA Nấc 2 (40% vốn): Chỉ đo sau 14:15 (khi nến ngày gần chốt); sau Đáy 1 thực thụ 2–5 phiên, lùi sát
        đáy cũ (<=1.8%), giữ vững đáy kèm thanh khoản cạn cung thật (0.25x–0.85x MA20).
      - MUA Nấc 3 (30% vốn): Sau nhịp rơi sâu, Bùng nổ theo đà (FTD) tăng >= +1.5% vượt dứt khoát MA20, vol nổ,
        dòng tiền lan tỏa >= 65% mã xanh.
      - BÁN Nấc 1 (Hạ 30%): Sau nhịp tăng nóng (>=+6% hoặc RSI>=70), phân phối mạnh / râu trên dài + Vol nổ.
      - BÁN Nấc 2 (Bán thêm 40%): Chỉ đo sau 14:15; test lại vùng Đỉnh 1 sau 2–7 phiên (trong biên 1.8%) nhưng
        không vượt được, vol yếu hoặc phân kỳ âm RSI.
      - BÁN Nấc 3 (Bán nốt 30%): Sau vùng đỉnh, giảm mạnh <= -1.5% gãy dứt khoát MA20 + Vol bán tháo + >=65% đỏ.
      - Bình thường: Nấc 0.
    """
    status = MarketStageStatus()
    if not cfg.get("enabled", True) or vnindex_df is None or len(vnindex_df) < 30:
        return status

    ind = compute_indicators(vnindex_df)
    if ind.empty or len(ind) < 25:
        return status

    last = ind.iloc[-1]
    close = float(last["close"])
    low = float(last["low"])
    high = float(last["high"])
    pct = float(last["pct_change"]) if pd.notna(last["pct_change"]) else 0.0
    rsi = float(last["rsi14"])
    ema20 = float(last["ema20"])
    ema20_dist = float(last["ema20_dist_pct"]) if pd.notna(last["ema20_dist_pct"]) else 0.0
    vol = float(last["volume"])
    vol_ratio = float(last["vol_ratio"]) if pd.notna(last["vol_ratio"]) else 1.0
    lower_wick = float(last["lower_wick_ratio"])
    upper_wick = float(last["upper_wick_ratio"])

    status.vnindex_close = close
    status.vnindex_pct = pct
    status.vnindex_rsi14 = rsi
    status.vnindex_vol_ratio = vol_ratio

    # Bối cảnh 20-30 phiên để phân biệt "vùng đáy/đỉnh thực sự" với rung lắc bình thường
    high_20 = float(ind["high"].tail(20).max())
    low_20 = float(ind["low"].tail(20).min())
    high_30 = float(ind["high"].tail(30).max())
    low_30 = float(ind["low"].tail(30).min())
    drawdown_from_high20 = ((low - high_20) / high_20) * 100.0 if high_20 > 0 else 0.0
    rally_from_low20 = ((high - low_20) / low_20) * 100.0 if low_20 > 0 else 0.0

    # Độ rộng thị trường từ rổ cổ phiếu theo dõi
    total_stks = len(stock_snapshots)
    green_breadth = (
        (sum(1 for s in stock_snapshots if float(s.get("pct_change", 0.0)) > 0.0) / total_stks) * 100.0
        if total_stks > 0
        else 50.0
    )
    red_breadth = (
        (sum(1 for s in stock_snapshots if float(s.get("pct_change", 0.0)) < 0.0) / total_stks) * 100.0
        if total_stks > 0
        else 50.0
    )
    floor_breadth = (
        (sum(1 for s in stock_snapshots if float(s.get("pct_change", 0.0)) <= -6.2) / total_stks) * 100.0
        if total_stks > 0
        else 0.0
    )

    recent_10 = ind.iloc[-11:-1]
    was_below_ma20 = bool((recent_10["close"] < recent_10["ema20"]).any())
    was_above_ma20 = bool((recent_10["close"] > recent_10["ema20"]).any())
    recent_10_min_low = float(recent_10["low"].min())
    recent_10_max_high = float(recent_10["high"].max())
    recent_10_min_rsi = float(recent_10["rsi14"].min())
    recent_10_max_rsi = float(recent_10["rsi14"].max())

    allow_low_vol = _can_evaluate_low_volume_stage(
        now_vn, str(cfg.get("low_vol_eval_after", "14:15"))
    )

    # =========================================================================
    # A. ĐÁNH GIÁ CHIỀU MUA TẠO ĐÁY (Ưu tiên Nấc 3 -> Nấc 2 -> Nấc 1)
    # =========================================================================
    b3 = cfg.get("buy_stage3_ftd", {})
    b3_prior_dd = float(b3.get("min_prior_drawdown_pct", -6.0))
    b3_gain = float(b3.get("min_gain_pct", 1.5))
    b3_vol = float(b3.get("min_vol_ratio", 1.35))
    b3_green = float(b3.get("min_green_breadth_pct", 65.0))
    breadth_ok_buy = (green_breadth >= b3_green) if total_stks > 0 else True
    prior_dd_30 = ((recent_10_min_low - high_30) / high_30) * 100.0 if high_30 > 0 else 0.0
    had_real_correction = prior_dd_30 <= b3_prior_dd or recent_10_min_rsi <= 40.0

    if (
        had_real_correction
        and pct >= b3_gain
        and close > ema20
        and was_below_ma20
        and vol_ratio >= b3_vol
        and breadth_ok_buy
    ):
        status.buy_stage = 3
        status.buy_name = "Nấc 3 — Bùng nổ theo đà (FTD)"
        status.buy_action = "Giải ngân nốt 30% vốn (nâng tổng tỷ trọng lên 100%)"
        status.buy_reasons = [
            f"VN-Index tăng mạnh {pct:+.2f}% (≥ +{b3_gain:.1f}%), vượt dứt khoát MA20 ({ema20:,.1f})",
            f"Thanh khoản bùng nổ {vol_ratio:.2f}x MA20 sau nhịp chỉnh ({prior_dd_30:.1f}% từ đỉnh 30 phiên)",
            f"Dòng tiền lan tỏa {green_breadth:.0f}% rổ cổ phiếu tăng xanh"
            if total_stks > 0
            else "Xác nhận dòng tiền lớn nhập cuộc",
        ]
    else:
        # Kiểm tra Nấc 2: Retest đáy 2 cạn cung (CHỈ đo khi nến ngày đã đủ thời lượng >= 14:15)
        b2 = cfg.get("buy_stage2_retest", {})
        if allow_low_vol:
            lb_min = int(b2.get("lookback_min_bars", 2))
            lb_max = int(b2.get("lookback_max_bars", 5))
            tol_pct = float(b2.get("low_tolerance_pct", 0.8))
            max_dist_above = float(b2.get("max_distance_above_bottom1_pct", 1.8))
            b2_max_vol = float(b2.get("max_vol_ratio", 0.85))
            b2_min_vol = float(b2.get("min_vol_ratio", 0.25))
            b2_vs_b1 = float(b2.get("max_vol_vs_bottom1", 0.75))
            b2_dd_req = float(b2.get("min_drawdown_at_bottom1_pct", -6.5))
            b2_rsi_req = float(b2.get("bottom1_rsi_max", 36.0))
            b2_wash_vol = float(b2.get("bottom1_washout_vol_min", 1.35))

            window_b1 = ind.iloc[-(lb_max + 1) : -lb_min] if len(ind) > lb_max + 2 else pd.DataFrame()
            if not window_b1.empty:
                b1_idx = int(window_b1["low"].idxmin())
                b1_row = ind.loc[b1_idx]
                b1_low = float(b1_row["low"])
                b1_vol = float(b1_row["volume"])
                b1_vol_ratio = float(b1_row["vol_ratio"]) if pd.notna(b1_row["vol_ratio"]) else 1.0
                b1_rsi = float(b1_row["rsi14"])
                b1_wick = float(b1_row["lower_wick_ratio"])

                # Đỉnh 20 phiên tính trước đáy 1 để đo xem đáy 1 có thực sự là sau một cú rơi sâu không
                pre_b1_start = max(0, b1_idx - 20)
                pre_b1_high = float(ind.iloc[pre_b1_start : b1_idx + 1]["high"].max())
                b1_drawdown = ((b1_low - pre_b1_high) / pre_b1_high) * 100.0 if pre_b1_high > 0 else 0.0

                b1_is_real_bottom = (
                    b1_drawdown <= b2_dd_req
                    or b1_rsi <= b2_rsi_req
                    or (b1_vol_ratio >= b2_wash_vol and b1_wick >= 0.30)
                )
                # Hôm nay phải thực sự lùi sát vùng đáy 1 (<= +1.8% phía trên đáy 1) và không thủng quá tol_pct
                near_b1 = b1_low * (1.0 - tol_pct / 100.0) <= low <= b1_low * (1.0 + max_dist_above / 100.0)
                holds_b1 = close >= b1_low
                dry_supply = (
                    b2_min_vol <= vol_ratio <= b2_max_vol
                    and (b1_vol <= 0 or vol <= b1_vol * b2_vs_b1)
                )
                pulled_back = pct <= 0.6

                if b1_is_real_bottom and near_b1 and holds_b1 and dry_supply and pulled_back:
                    bars_ago = (len(ind) - 1) - b1_idx
                    status.buy_stage = 2
                    status.buy_name = "Nấc 2 — Retest đáy 2 cạn cung"
                    status.buy_action = "Giải ngân thêm 40% vốn (nâng tổng tỷ trọng lên 70%)"
                    status.buy_reasons = [
                        f"Lùi kiểm định sát đáy 1 ({b1_low:,.1f}, đã rơi {b1_drawdown:.1f}% từ đỉnh) sau {bars_ago} phiên và giữ vững đáy (đóng cửa {close:,.1f})",
                        f"Thanh khoản cuối phiên cạn cung rõ rệt ({vol_ratio:.2f}x MA20, giảm {(1 - vol / max(b1_vol, 1)) * 100:.0f}% so với đáy 1)",
                    ]

        # Nếu chưa đạt Nấc 3 hoặc Nấc 2 -> Kiểm tra Nấc 1: Wash-out rút chân
        if status.buy_stage == 0:
            b1 = cfg.get("buy_stage1_washout", {})
            b1_dd_req = float(b1.get("min_drawdown_from_high_pct", -6.0))
            b1_rsi_max = float(b1.get("rsi_max", 36.0))
            b1_wick_min = float(b1.get("min_lower_wick_ratio", 0.35))
            b1_rebound_min = float(b1.get("min_rebound_from_low_pct", 1.2))
            b1_vol_min = float(b1.get("min_vol_ratio", 1.40))
            b1_max_floor = float(b1.get("max_remaining_floor_pct", 12.0))

            rebound_from_low_pct = ((close - low) / low) * 100.0 if low > 0 else 0.0
            real_selloff = drawdown_from_high20 <= b1_dd_req or rsi <= b1_rsi_max
            swept_floor_ok = floor_breadth <= b1_max_floor

            if (
                real_selloff
                and lower_wick >= b1_wick_min
                and rebound_from_low_pct >= b1_rebound_min
                and vol_ratio >= b1_vol_min
                and swept_floor_ok
            ):
                status.buy_stage = 1
                status.buy_name = "Nấc 1 — Wash-out rút chân"
                status.buy_action = "Giải ngân thăm dò 30% vốn"
                status.buy_reasons = [
                    f"Rút chân mạnh {lower_wick * 100:.0f}% biên độ nến (hồi +{rebound_from_low_pct:.2f}% từ đáy phiên {low:,.1f}, đã giảm {drawdown_from_high20:.1f}% từ đỉnh 20 phiên)",
                    f"Thanh khoản bùng nổ {vol_ratio:.2f}x MA20 (vùng cao trào quét sạch lệnh bán sàn)",
                    f"RSI vùng thấp ({rsi:.1f}), tỷ lệ mã còn nằm sàn chỉ {floor_breadth:.0f}%",
                ]

    # =========================================================================
    # B. ĐÁNH GIÁ CHIỀU BÁN TẠO ĐỈNH (Ưu tiên Nấc 3 -> Nấc 2 -> Nấc 1)
    # =========================================================================
    s3 = cfg.get("sell_stage3_breakdown", {})
    s3_prior_rally = float(s3.get("min_prior_rally_pct", 6.0))
    s3_drop = float(s3.get("max_drop_pct", -1.5))
    s3_vol = float(s3.get("min_vol_ratio", 1.35))
    s3_red = float(s3.get("min_red_breadth_pct", 65.0))
    breadth_ok_sell = (red_breadth >= s3_red) if total_stks > 0 else True
    prior_rally_30 = ((recent_10_max_high - low_30) / low_30) * 100.0 if low_30 > 0 else 0.0
    had_real_rally = prior_rally_30 >= s3_prior_rally or recent_10_max_rsi >= 64.0

    if (
        had_real_rally
        and pct <= s3_drop
        and close < ema20
        and was_above_ma20
        and vol_ratio >= s3_vol
        and breadth_ok_sell
    ):
        status.sell_stage = 3
        status.sell_name = "Nấc 3 — Gãy xu hướng (Xác nhận đỉnh)"
        status.sell_action = "Bán nốt 30% danh mục còn lại — đưa về tiền mặt / phòng thủ"
        status.sell_reasons = [
            f"VN-Index giảm mạnh {pct:+.2f}% (≤ {s3_drop:.1f}%), gãy dứt khoát MA20 ({ema20:,.1f})",
            f"Thanh khoản bán tháo bùng nổ {vol_ratio:.2f}x MA20 sau nhịp tăng ({prior_rally_30:+.1f}% từ đáy 30 phiên)",
            f"Áp lực bán lan tỏa {red_breadth:.0f}% rổ cổ phiếu giảm đỏ"
            if total_stks > 0
            else "Xác nhận dòng tiền lớn thoát hàng",
        ]
    else:
        # Kiểm tra Bán Nấc 2: Test đỉnh 2 yếu lực / Bull-trap (CHỈ đo khi nến ngày đã đủ thời lượng >= 14:15)
        s2 = cfg.get("sell_stage2_retest_top", {})
        if allow_low_vol:
            s2_min = int(s2.get("lookback_min_bars", 2))
            s2_max = int(s2.get("lookback_max_bars", 7))
            s2_tol = float(s2.get("high_tolerance_pct", 1.2))
            s2_max_dist_below = float(s2.get("max_distance_below_top1_pct", 1.8))
            s2_max_vol = float(s2.get("max_vol_ratio", 0.85))
            s2_min_vol = float(s2.get("min_vol_ratio", 0.25))
            s2_vs_t1 = float(s2.get("max_vol_vs_top1", 0.78))
            s2_rally_req = float(s2.get("min_rally_at_top1_pct", 6.5))
            s2_rsi_req = float(s2.get("top1_rsi_min", 68.0))

            window_t1 = ind.iloc[-(s2_max + 1) : -s2_min] if len(ind) > s2_max + 2 else pd.DataFrame()
            if not window_t1.empty:
                t1_idx = int(window_t1["high"].idxmax())
                t1_row = ind.loc[t1_idx]
                t1_high = float(t1_row["high"])
                t1_vol = float(t1_row["volume"])
                t1_rsi = float(t1_row["rsi14"])

                pre_t1_start = max(0, t1_idx - 20)
                pre_t1_low = float(ind.iloc[pre_t1_start : t1_idx + 1]["low"].min())
                t1_rally = ((t1_high - pre_t1_low) / pre_t1_low) * 100.0 if pre_t1_low > 0 else 0.0

                t1_is_real_top = t1_rally >= s2_rally_req or t1_rsi >= s2_rsi_req
                near_t1 = t1_high * (1.0 - s2_max_dist_below / 100.0) <= high <= t1_high * (1.0 + s2_tol / 100.0)
                failed_breakout = close <= t1_high
                weak_vol = (
                    s2_min_vol <= vol_ratio <= s2_max_vol
                    and (t1_vol <= 0 or vol <= t1_vol * s2_vs_t1)
                )
                bear_div = has_bearish_rsi_divergence(ind)

                if t1_is_real_top and near_t1 and failed_breakout and (weak_vol or bear_div):
                    bars_ago = (len(ind) - 1) - t1_idx
                    status.sell_stage = 2
                    status.sell_name = "Nấc 2 — Test đỉnh 2 yếu lực (Bull-trap)"
                    status.sell_action = "Bán thêm 40% danh mục (hạ tỷ trọng cổ phiếu còn 30%)"
                    reasons_s2 = [
                        f"Kiểm định lại đỉnh 1 ({t1_high:,.1f}, sau nhịp tăng {t1_rally:+.1f}%) sau {bars_ago} phiên nhưng không vượt được (đóng cửa {close:,.1f})"
                    ]
                    if weak_vol:
                        reasons_s2.append(f"Cầu cuối phiên suy yếu rõ rệt (Vol chỉ {vol_ratio:.2f}x MA20)")
                    if bear_div:
                        reasons_s2.append(f"Xuất hiện phân kỳ âm RSI ({rsi:.1f} < đỉnh cũ {t1_rsi:.1f})")
                    status.sell_reasons = reasons_s2

        # Nếu chưa đạt Bán Nấc 3 hoặc 2 -> Kiểm tra Bán Nấc 1: Phân phối sớm vùng cao
        if status.sell_stage == 0:
            s1 = cfg.get("sell_stage1_distribution", {})
            s1_rally_req = float(s1.get("min_rally_from_low_pct", 6.0))
            s1_rsi_min = float(s1.get("rsi_min", 70.0))
            s1_wick = float(s1.get("min_upper_wick_ratio", 0.35))
            s1_drop = float(s1.get("min_drop_pct", -0.8))
            s1_vol = float(s1.get("min_vol_ratio", 1.40))

            overheated = rally_from_low20 >= s1_rally_req or rsi >= s1_rsi_min
            rejection_candle = upper_wick >= s1_wick or pct <= s1_drop
            pullback_from_high_pct = ((high - close) / high) * 100.0 if high > 0 else 0.0

            if overheated and rejection_candle and vol_ratio >= s1_vol:
                status.sell_stage = 1
                status.sell_name = "Nấc 1 — Phân phối sớm vùng đỉnh"
                status.sell_action = "Hạ tỷ trọng 30% danh mục, thu gọn margin"
                status.sell_reasons = [
                    f"Thị trường vùng nóng (tăng {rally_from_low20:+.1f}% từ đáy 20 phiên, RSI {rsi:.1f}, cách MA20 {ema20_dist:+.1f}%)",
                    f"Áp lực chốt lời mạnh (râu trên {upper_wick * 100:.0f}%, lùi -{pullback_from_high_pct:.2f}% từ đỉnh phiên)",
                    f"Thanh khoản phân phối đột biến {vol_ratio:.2f}x MA20",
                ]

    return status


def evaluate_fund_ma_signal(
    code: str,
    df: pd.DataFrame,
    ma_weeks: int = 100,
) -> tuple[FundAlert | None, dict[str, Any]]:
    """Đánh giá 1 Chứng chỉ quỹ mở theo đường trung bình động `ma_weeks` tuần."""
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
    timeframe: str = "1W",
) -> tuple[SymbolAlert | None, dict[str, Any] | None]:
    """Đánh giá 1 mã cổ phiếu/coin theo bộ 3/3 tiêu chí Vùng Đáy hoặc 3/3 tiêu chí Vùng Đỉnh."""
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

    # --- KIỂM TRA 3/3 VÙNG ĐÁY ---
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
                timeframe=timeframe,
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

    # --- KIỂM TRA 3/3 VÙNG ĐỈNH ---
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
                timeframe=timeframe,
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
    """Phát hiện hiện tượng CALL MARGIN CHÉO CẤP DOANH NGHIỆP & lan truyền hệ sinh thái."""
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
        if chg <= floor_th and vol_r <= illiquid_vol_max:
            tags.append(f"nhốt sàn trắng bên mua (Vol {vol_r:.2f}x MA20)")
        if consec_flr >= min_consec:
            tags.append(f"nằm sàn {consec_flr} phiên liên tiếp")
        elif consec_sev >= min_consec:
            tags.append(f"giảm sâu {consec_sev} phiên liên tiếp")
        if chg <= severe_th and chg_5d <= crash_5d_th and vol_r >= forced_vol_min:
            tags.append(f"xả giải chấp mạnh (5 phiên {chg_5d:+.1f}%, Vol {vol_r:.2f}x MA20)")

        if tags:
            triggered_map[sym] = s
            cases.append(f"{sym} ({chg:+.1f}%): " + "; ".join(tags))

    if not triggered_map:
        return None

    snap_by_sym = {str(s["symbol"]).upper(): s for s in stock_snapshots}
    ecosystems_hit: list[str] = []
    for eco_name, members in ecosystems.items():
        members_upper = [str(m).upper() for m in members]
        severe_members = [
            m
            for m in members_upper
            if m in snap_by_sym and float(snap_by_sym[m].get("pct_change", 0.0)) <= severe_th
        ]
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
