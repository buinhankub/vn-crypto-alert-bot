"""Kiểm thử đơn vị cho 3/3 Đáy/Đỉnh, Nấc 0-3 Mua/Bán (chống báo giả buổi sáng), Call Margin & CCQ."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from bot.config import is_heartbeat_window, is_vn_trading_time, load_config
from bot.fund_data import normalize_fund_code
from bot.indicators import resample_ohlcv
from bot.notifier import build_heartbeat_message, build_telegram_message
from bot.signals import (
    MarketStageStatus,
    detect_corporate_cross_margin_call,
    detect_crypto_cross_margin_call,
    detect_vn_cross_margin_call,
    evaluate_fund_ma_signal,
    evaluate_symbol_signals,
    evaluate_vn_market_stages,
)
from bot.state import AlertState


def _make_ohlcv(
    closes: list[float],
    volumes: list[float],
    lower_wick_last: float = 0.0,
    upper_wick_last: float = 0.0,
) -> pd.DataFrame:
    n = len(closes)
    ts = pd.date_range("2026-01-01", periods=n, freq="D", tz="UTC")
    opens = [closes[0]] + closes[:-1]
    highs = [max(o, c) * 1.005 for o, c in zip(opens, closes)]
    lows = [min(o, c) * 0.995 for o, c in zip(opens, closes)]
    if lower_wick_last > 0:
        lows[-1] = min(opens[-1], closes[-1]) * (1.0 - lower_wick_last)
    if upper_wick_last > 0:
        highs[-1] = max(opens[-1], closes[-1]) * (1.0 + upper_wick_last)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )


class TestMarketAlertBot(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        self.tz = ZoneInfo("Asia/Ho_Chi_Minh")
        self.t_morning = datetime(2026, 12, 11, 9, 45, tzinfo=self.tz)
        self.t_close = datetime(2026, 12, 11, 14, 30, tzinfo=self.tz)

    def test_bottom_3_of_3_signal(self) -> None:
        closes = [100.0 + (i % 2) * 0.4 for i in range(45)] + [
            97.0, 94.0, 91.0, 88.5, 86.0, 83.5, 80.0, 76.5, 73.0
        ]
        vols = [1_000_000.0] * (len(closes) - 1) + [2_800_000.0]
        df = _make_ohlcv(closes, vols, lower_wick_last=0.04)

        alert, snap = evaluate_symbol_signals("VN", "SSI", df, self.cfg["vn_stock"]["signals_weekly"])
        self.assertIsNotNone(snap)
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert.alert_type, "BOTTOM_3_3")
        self.assertEqual(len(alert.reasons), 3)

    def test_top_3_of_3_signal(self) -> None:
        closes = [100.0 - (i % 2) * 0.3 for i in range(45)] + [
            103.0, 106.5, 110.0, 114.0, 118.5, 123.0, 128.0, 133.5, 139.0
        ]
        vols = [1_000_000.0] * (len(closes) - 1) + [2_900_000.0]
        df = _make_ohlcv(closes, vols, upper_wick_last=0.04)

        alert, snap = evaluate_symbol_signals("CRYPTO", "BTCUSDT", df, self.cfg["crypto"]["signals_monthly"])
        self.assertIsNotNone(snap)
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert.alert_type, "TOP_3_3")
        self.assertEqual(len(alert.reasons), 3)

    def test_no_false_stage2_in_morning_or_mild_pullback(self) -> None:
        """Tái hiện đúng case 09:45 11/12/2026: mới chỉnh nhẹ -2% và vol 0.15x buổi sáng -> PHẢI là Nấc 0."""
        stage_cfg = self.cfg["vn_stock"]["market_stages"]
        neutral_snaps = [{"symbol": f"S{i}", "pct_change": -0.2} for i in range(20)]

        # Case A: Thị trường chỉ rung lắc nhẹ ~2% quanh 1667, đáy 2 phiên trước 1632, vol 0.15x lúc 09:45
        closes_mild = [1680.0] * 38 + [1665.0, 1645.0, 1672.0, 1667.5]
        vols_mild = [800_000_000.0] * 41 + [120_000_000.0]  # 0.15x MA20
        df_mild = _make_ohlcv(closes_mild, vols_mild)
        df_mild.loc[df_mild.index[-3], "low"] = 1632.2
        st_morning = evaluate_vn_market_stages(df_mild, neutral_snaps, stage_cfg, now_vn=self.t_morning)
        self.assertEqual(st_morning.buy_stage, 0)
        self.assertEqual(st_morning.sell_stage, 0)

        # Ngay cả cuối phiên 14:30, cú chỉnh nhẹ -2.8% chưa phải vùng đáy thực thụ -> vẫn phải Nấc 0
        st_mild_close = evaluate_vn_market_stages(df_mild, neutral_snaps, stage_cfg, now_vn=self.t_close)
        self.assertEqual(st_mild_close.buy_stage, 0)

    def test_market_stages_buy_0_to_3(self) -> None:
        stage_cfg = self.cfg["vn_stock"]["market_stages"]
        neutral_snaps = [{"symbol": f"S{i}", "pct_change": 0.2 if i % 2 == 0 else -0.2} for i in range(20)]

        # Nấc 0: đi ngang bình thường
        closes_0 = [1250.0 + (i % 3) * 1.5 for i in range(45)]
        df_0 = _make_ohlcv(closes_0, [800_000_000.0] * len(closes_0))
        st0 = evaluate_vn_market_stages(df_0, neutral_snaps, stage_cfg, now_vn=self.t_close)
        self.assertEqual(st0.buy_stage, 0)
        self.assertEqual(st0.sell_stage, 0)

        # Nấc 1 Mua: Sau nhịp rơi sâu > 6%, Wash-out rút chân + thanh khoản đột biến (30% vốn)
        closes_b1 = [1280.0] * 35 + [1260.0, 1240.0, 1220.0, 1200.0, 1185.0, 1175.0, 1180.0]
        vols_b1 = [700_000_000.0] * (len(closes_b1) - 1) + [1_400_000_000.0]
        df_b1 = _make_ohlcv(closes_b1, vols_b1, lower_wick_last=0.03)
        st1 = evaluate_vn_market_stages(df_b1, neutral_snaps, stage_cfg, now_vn=self.t_close)
        self.assertEqual(st1.buy_stage, 1)
        self.assertIn("30%", st1.buy_action)

        # Nấc 2 Mua: Sau Đáy 1 thực sự (rơi >7%), lùi sát đáy 1 sau 4 phiên, vol cạn cung (0.65x) lúc 14:30
        closes_b2 = [1290.0] * 35 + [1260.0, 1230.0, 1200.0, 1175.0, 1202.0, 1208.0, 1195.0, 1185.0]
        vols_b2 = [700_000_000.0] * 38 + [1_350_000_000.0, 850_000_000.0, 720_000_000.0, 620_000_000.0, 460_000_000.0]
        df_b2 = _make_ohlcv(closes_b2, vols_b2)
        df_b2.loc[df_b2.index[-5], "low"] = 1170.0
        df_b2.loc[df_b2.index[-1], "low"] = 1178.0  # Cách đáy 1 chỉ +0.68% (< 1.8%)
        # Lúc 09:45 sáng -> không được kích hoạt Nấc 2
        self.assertEqual(
            evaluate_vn_market_stages(df_b2, neutral_snaps, stage_cfg, now_vn=self.t_morning).buy_stage,
            0,
        )
        # Lúc 14:30 chiều -> kích hoạt đúng Nấc 2 (40% vốn)
        st2 = evaluate_vn_market_stages(df_b2, neutral_snaps, stage_cfg, now_vn=self.t_close)
        self.assertEqual(st2.buy_stage, 2)
        self.assertIn("40%", st2.buy_action)

        # Nấc 3 Mua: Bùng nổ theo đà (FTD) sau nhịp chỉnh sâu, tăng >= +1.5% vượt MA20 + vol nổ + lan tỏa (30%)
        closes_b3 = [1290.0] * 35 + [1255.0, 1225.0, 1205.0, 1212.0, 1228.0, 1236.0, 1272.0]
        vols_b3 = [700_000_000.0] * (len(closes_b3) - 1) + [1_300_000_000.0]
        df_b3 = _make_ohlcv(closes_b3, vols_b3)
        green_snaps = [{"symbol": f"S{i}", "pct_change": 2.5 if i < 16 else -0.3} for i in range(20)]
        st3 = evaluate_vn_market_stages(df_b3, green_snaps, stage_cfg, now_vn=self.t_close)
        self.assertEqual(st3.buy_stage, 3)
        self.assertIn("30%", st3.buy_action)

    def test_market_stages_sell_1_to_3(self) -> None:
        stage_cfg = self.cfg["vn_stock"]["market_stages"]
        neutral_snaps = [{"symbol": f"S{i}", "pct_change": 0.1 if i % 2 == 0 else -0.1} for i in range(20)]

        # Nấc 1 Bán: Sau nhịp tăng nóng > +6%, nến râu trên phân phối + vol đột biến (hạ 30%)
        closes_s1 = [1200.0] * 35 + [1218.0, 1236.0, 1255.0, 1275.0, 1295.0, 1315.0, 1308.0]
        vols_s1 = [700_000_000.0] * (len(closes_s1) - 1) + [1_450_000_000.0]
        df_s1 = _make_ohlcv(closes_s1, vols_s1, upper_wick_last=0.03)
        st_s1 = evaluate_vn_market_stages(df_s1, neutral_snaps, stage_cfg, now_vn=self.t_close)
        self.assertEqual(st_s1.sell_stage, 1)
        self.assertIn("30%", st_s1.sell_action)

        # Nấc 2 Bán: Sau Đỉnh 1 tăng > +6.5%, test sát đỉnh 1 sau 4 phiên, vol suy yếu lúc 14:30 (bán thêm 40%)
        closes_s2 = [1200.0] * 35 + [1225.0, 1255.0, 1285.0, 1315.0, 1290.0, 1285.0, 1298.0, 1304.0]
        vols_s2 = [700_000_000.0] * 38 + [1_300_000_000.0, 820_000_000.0, 700_000_000.0, 610_000_000.0, 470_000_000.0]
        df_s2 = _make_ohlcv(closes_s2, vols_s2)
        df_s2.loc[df_s2.index[-5], "high"] = 1320.0
        df_s2.loc[df_s2.index[-1], "high"] = 1314.0  # Cách đỉnh 1 chỉ 0.45% (< 1.8%)
        self.assertEqual(
            evaluate_vn_market_stages(df_s2, neutral_snaps, stage_cfg, now_vn=self.t_morning).sell_stage,
            0,
        )
        st_s2 = evaluate_vn_market_stages(df_s2, neutral_snaps, stage_cfg, now_vn=self.t_close)
        self.assertEqual(st_s2.sell_stage, 2)
        self.assertIn("40%", st_s2.sell_action)

        # Nấc 3 Bán: Sau vùng đỉnh, giảm <= -1.5% gãy dứt khoát MA20 + vol bán tháo + lan tỏa đỏ (bán nốt 30%)
        closes_s3 = [1200.0] * 35 + [1235.0, 1265.0, 1295.0, 1288.0, 1278.0, 1272.0, 1215.0]
        vols_s3 = [700_000_000.0] * (len(closes_s3) - 1) + [1_350_000_000.0]
        df_s3 = _make_ohlcv(closes_s3, vols_s3)
        red_snaps = [{"symbol": f"S{i}", "pct_change": -2.5 if i < 16 else 0.4} for i in range(20)]
        st_s3 = evaluate_vn_market_stages(df_s3, red_snaps, stage_cfg, now_vn=self.t_close)
        self.assertEqual(st_s3.sell_stage, 3)
        self.assertIn("30%", st_s3.sell_action)

    def test_fund_ma100_weekly_signal(self) -> None:
        self.assertEqual(normalize_fund_code("VBCF-BCF"), "VCBF-BCF")
        self.assertEqual(normalize_fund_code("VBCF-MGF"), "VCBF-MGF")
        self.assertEqual(normalize_fund_code("vmeef"), "VMEEF")

        dates = pd.date_range("2024-01-05", periods=110, freq="W-FRI")
        navs_below = [40_000.0] * 108 + [37_500.0, 36_000.0]
        df_below = pd.DataFrame({"date": dates, "nav": navs_below})

        alert, snap = evaluate_fund_ma_signal("VCBF-BCF", df_below, ma_weeks=100)
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertTrue(snap["below_ma"])
        self.assertLess(alert.diff_pct, 0.0)

    def test_corporate_and_market_cross_margin_call(self) -> None:
        corp_cfg = self.cfg["vn_stock"]["corporate_cross_margin"]
        snapshots_crisis = [
            {
                "symbol": "NVL",
                "price": 11.2,
                "pct_change": -6.8,
                "pct_change_5d": -18.5,
                "consecutive_severe_days": 2,
                "consecutive_floor_days": 2,
                "vol_ratio": 0.28,
            },
            {
                "symbol": "PDR",
                "price": 18.4,
                "pct_change": -6.5,
                "pct_change_5d": -16.2,
                "consecutive_severe_days": 2,
                "consecutive_floor_days": 1,
                "vol_ratio": 2.6,
            },
        ]
        self.assertIsNotNone(detect_corporate_cross_margin_call(snapshots_crisis, corp_cfg))

        idx_snaps = {
            "VNINDEX": {"price": 1210.5, "pct_change": -3.1, "vol_ratio": 1.8},
            "VN30": {"price": 1245.2, "pct_change": -3.4, "vol_ratio": 1.9},
        }
        stock_snaps = [
            {
                "symbol": f"STK{i}",
                "price": 20.0,
                "pct_change": -6.8 if i < 6 else -5.0 if i < 14 else -2.0,
                "vol_ratio": 1.7,
            }
            for i in range(20)
        ]
        self.assertIsNotNone(detect_vn_cross_margin_call(idx_snaps, stock_snaps, self.cfg["vn_stock"]["cross_margin_call"]))

    def test_heartbeat_and_cooldown(self) -> None:
        hb_stage0 = build_heartbeat_message(
            datetime(2026, 12, 11, 15, 10, tzinfo=self.tz),
            [{"label": "VN-Index", "ok": True, "price": 1667.5, "pct_change": -0.27, "rsi14": 49.2}],
            {"ok": True, "price": 96420.5, "pct_24h": 1.45, "rsi14": 56.3},
            31,
            15,
            stage_status=MarketStageStatus(),
        )
        self.assertIn("Nấc 0", hb_stage0)
        self.assertTrue(is_vn_trading_time(self.cfg, self.t_morning))
        self.assertTrue(is_heartbeat_window(self.cfg, datetime(2026, 12, 11, 15, 10, tzinfo=self.tz)))

        with tempfile.TemporaryDirectory() as tmpdir:
            st = AlertState(Path(tmpdir) / "alert_state.json")
            t0 = datetime.now(timezone.utc) - timedelta(hours=1)
            self.assertTrue(st.can_send("VN:MARKET_STAGE:B1:S0", 180, now=t0))
            st.mark_sent("VN:MARKET_STAGE:B1:S0", now=t0)
            st.save()
            self.assertFalse(st.can_send("VN:MARKET_STAGE:B1:S0", 180, now=t0 + timedelta(minutes=60)))



    def test_weekly_and_monthly_resampling_and_labels(self) -> None:
        # Tạo 900 ngày giao dịch (~3.5 năm) để kiểm thử gom nến 1W và 1M
        n = 900
        ts = pd.date_range("2023-01-02", periods=n, freq="B", tz="UTC")
        closes = [100.0 + (i % 5) * 0.5 for i in range(n - 60)] + [
            100.0 - k * 0.7 for k in range(60)
        ]
        vols = [1_000_000.0] * (n - 20) + [3_500_000.0] * 20
        df_daily = pd.DataFrame(
            {
                "timestamp": ts,
                "open": closes,
                "high": [c * 1.01 for c in closes],
                "low": [c * 0.97 for c in closes],
                "close": closes,
                "volume": vols,
            }
        )
        df_w = resample_ohlcv(df_daily, "1W")
        df_m = resample_ohlcv(df_daily, "1M")
        self.assertGreaterEqual(len(df_w), 150)
        self.assertGreaterEqual(len(df_m), 40)

        alert_w, _ = evaluate_symbol_signals("VN", "HPG", df_w, self.cfg["vn_stock"]["signals_weekly"], timeframe="1W")
        alert_m, _ = evaluate_symbol_signals("VN", "HPG", df_m, self.cfg["vn_stock"]["signals_monthly"], timeframe="1M")
        self.assertIsNotNone(alert_w)
        self.assertIsNotNone(alert_m)
        assert alert_w is not None and alert_m is not None
        self.assertEqual(alert_w.timeframe, "1W")
        self.assertEqual(alert_m.timeframe, "1M")

        msg = build_telegram_message(self.t_close, [], [alert_w, alert_m])
        self.assertIn("Tuần 1W", msg)
        self.assertIn("Tháng 1M", msg)


if __name__ == "__main__":
    unittest.main()
