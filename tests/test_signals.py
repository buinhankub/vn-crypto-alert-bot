"""Kiểm thử đơn vị cho 3/3 Đáy/Đỉnh, Nấc 0-3 Mua/Bán, Call Margin chéo (TT & DN), CCQ và điểm danh 15:10."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from bot.config import is_heartbeat_window, is_vn_trading_time, load_config
from bot.fund_data import normalize_fund_code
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

    def test_bottom_3_of_3_signal(self) -> None:
        closes = [100.0 + (i % 2) * 0.4 for i in range(45)] + [
            97.0, 94.0, 91.0, 88.5, 86.0, 83.5, 80.0, 76.5, 73.0
        ]
        vols = [1_000_000.0] * (len(closes) - 1) + [2_800_000.0]
        df = _make_ohlcv(closes, vols, lower_wick_last=0.04)

        alert, snap = evaluate_symbol_signals("VN", "SSI", df, self.cfg["vn_stock"]["signals"])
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

        alert, snap = evaluate_symbol_signals("CRYPTO", "BTCUSDT", df, self.cfg["crypto"]["signals"])
        self.assertIsNotNone(snap)
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert.alert_type, "TOP_3_3")
        self.assertEqual(len(alert.reasons), 3)

    def test_market_stages_buy_0_to_3(self) -> None:
        stage_cfg = self.cfg["vn_stock"]["market_stages"]
        neutral_snaps = [{"symbol": f"S{i}", "pct_change": 0.2 if i % 2 == 0 else -0.2} for i in range(20)]

        # Nấc 0: đi ngang bình thường
        closes_0 = [1250.0 + (i % 3) * 1.5 for i in range(45)]
        df_0 = _make_ohlcv(closes_0, [800_000_000.0] * len(closes_0))
        st0 = evaluate_vn_market_stages(df_0, neutral_snaps, stage_cfg)
        self.assertEqual(st0.buy_stage, 0)
        self.assertEqual(st0.sell_stage, 0)

        # Nấc 1 Mua: Wash-out rút chân + thanh khoản đột biến (30% vốn)
        closes_b1 = [1260.0] * 35 + [1245.0, 1230.0, 1215.0, 1200.0, 1188.0, 1182.0, 1185.0]
        vols_b1 = [700_000_000.0] * (len(closes_b1) - 1) + [1_400_000_000.0]
        df_b1 = _make_ohlcv(closes_b1, vols_b1, lower_wick_last=0.03)
        st1 = evaluate_vn_market_stages(df_b1, neutral_snaps, stage_cfg)
        self.assertEqual(st1.buy_stage, 1)
        self.assertIn("30%", st1.buy_action)

        # Nấc 2 Mua: Retest đáy 2 cạn cung sau 3 phiên (40% vốn)
        closes_b2 = [1260.0] * 35 + [1240.0, 1220.0, 1195.0, 1175.0, 1198.0, 1205.0, 1192.0, 1186.0]
        vols_b2 = [700_000_000.0] * 38 + [1_350_000_000.0, 850_000_000.0, 720_000_000.0, 620_000_000.0, 480_000_000.0]
        df_b2 = _make_ohlcv(closes_b2, vols_b2)
        df_b2.loc[df_b2.index[-5], "low"] = 1170.0  # Đáy 1 cách 4 phiên
        df_b2.loc[df_b2.index[-1], "low"] = 1178.0  # Giữ vững trên đáy 1
        st2 = evaluate_vn_market_stages(df_b2, neutral_snaps, stage_cfg)
        self.assertEqual(st2.buy_stage, 2)
        self.assertIn("40%", st2.buy_action)

        # Nấc 3 Mua: Bùng nổ theo đà (FTD) tăng >= +1.5% vượt MA20 + vol nổ + lan tỏa (30% vốn)
        closes_b3 = [1250.0] * 35 + [1235.0, 1220.0, 1210.0, 1215.0, 1225.0, 1232.0, 1265.0]
        vols_b3 = [700_000_000.0] * (len(closes_b3) - 1) + [1_300_000_000.0]
        df_b3 = _make_ohlcv(closes_b3, vols_b3)
        green_snaps = [{"symbol": f"S{i}", "pct_change": 2.5 if i < 16 else -0.3} for i in range(20)]
        st3 = evaluate_vn_market_stages(df_b3, green_snaps, stage_cfg)
        self.assertEqual(st3.buy_stage, 3)
        self.assertIn("30%", st3.buy_action)

    def test_market_stages_sell_1_to_3(self) -> None:
        stage_cfg = self.cfg["vn_stock"]["market_stages"]
        neutral_snaps = [{"symbol": f"S{i}", "pct_change": 0.1 if i % 2 == 0 else -0.1} for i in range(20)]

        # Nấc 1 Bán: Phân phối sớm vùng quá mua + râu trên dài + vol đột biến (hạ 30%)
        closes_s1 = [1200.0] * 35 + [1215.0, 1230.0, 1248.0, 1265.0, 1285.0, 1305.0, 1300.0]
        vols_s1 = [700_000_000.0] * (len(closes_s1) - 1) + [1_450_000_000.0]
        df_s1 = _make_ohlcv(closes_s1, vols_s1, upper_wick_last=0.03)
        st_s1 = evaluate_vn_market_stages(df_s1, neutral_snaps, stage_cfg)
        self.assertEqual(st_s1.sell_stage, 1)
        self.assertIn("30%", st_s1.sell_action)

        # Nấc 2 Bán: Test đỉnh 2 yếu lực (vol cạn) sau 3 phiên (bán thêm 40%)
        closes_s2 = [1200.0] * 35 + [1220.0, 1245.0, 1275.0, 1305.0, 1282.0, 1278.0, 1292.0, 1298.0]
        vols_s2 = [700_000_000.0] * 38 + [1_300_000_000.0, 820_000_000.0, 700_000_000.0, 610_000_000.0, 480_000_000.0]
        df_s2 = _make_ohlcv(closes_s2, vols_s2)
        df_s2.loc[df_s2.index[-5], "high"] = 1315.0  # Đỉnh 1 cách 4 phiên
        df_s2.loc[df_s2.index[-1], "high"] = 1310.0  # Test lại nhưng không vượt
        st_s2 = evaluate_vn_market_stages(df_s2, neutral_snaps, stage_cfg)
        self.assertEqual(st_s2.sell_stage, 2)
        self.assertIn("40%", st_s2.sell_action)

        # Nấc 3 Bán: Gãy MA20 giảm <= -1.5% + vol bán tháo + lan tỏa đỏ (bán nốt 30%)
        closes_s3 = [1250.0] * 35 + [1265.0, 1280.0, 1295.0, 1288.0, 1278.0, 1272.0, 1235.0]
        vols_s3 = [700_000_000.0] * (len(closes_s3) - 1) + [1_350_000_000.0]
        df_s3 = _make_ohlcv(closes_s3, vols_s3)
        red_snaps = [{"symbol": f"S{i}", "pct_change": -2.5 if i < 16 else 0.4} for i in range(20)]
        st_s3 = evaluate_vn_market_stages(df_s3, red_snaps, stage_cfg)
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
        self.assertEqual(alert.ma_weeks, 100)

        navs_above = [40_000.0] * 108 + [42_000.0, 44_500.0]
        df_above = pd.DataFrame({"date": dates, "nav": navs_above})
        alert_none, snap_above = evaluate_fund_ma_signal("VMEEF", df_above, ma_weeks=100)
        self.assertIsNone(alert_none)
        self.assertFalse(snap_above["below_ma"])
        self.assertGreater(snap_above["diff_pct"], 0.0)

    def test_corporate_cross_margin_call_detector(self) -> None:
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
        corp_alert = detect_corporate_cross_margin_call(snapshots_crisis, corp_cfg)
        self.assertIsNotNone(corp_alert)
        assert corp_alert is not None
        self.assertEqual(corp_alert.severity, "KHẨN CẤP")

    def test_vn_and_crypto_cross_margin_call(self) -> None:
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
        cm_vn = detect_vn_cross_margin_call(idx_snaps, stock_snaps, self.cfg["vn_stock"]["cross_margin_call"])
        self.assertIsNotNone(cm_vn)

        coin_snaps = [{"symbol": "BTCUSDT", "price": 82000.0, "pct_change": -3.8, "vol_ratio": 2.4}] + [
            {"symbol": f"ALT{i}USDT", "price": 10.0, "pct_change": -5.2, "vol_ratio": 2.2}
            for i in range(10)
        ]
        tickers_24h = {"BTCUSDT": {"priceChangePercent": -7.2}}
        for i in range(10):
            tickers_24h[f"ALT{i}USDT"] = {"priceChangePercent": -11.5 if i < 8 else -3.0}
        cm_cr = detect_crypto_cross_margin_call(coin_snaps, tickers_24h, self.cfg["crypto"]["cross_margin_call"])
        self.assertIsNotNone(cm_cr)

    def test_heartbeat_shows_stage0_and_active_stage(self) -> None:
        tz = ZoneInfo("Asia/Ho_Chi_Minh")
        hb_stage0 = build_heartbeat_message(
            datetime(2026, 12, 10, 15, 10, tzinfo=tz),
            [{"label": "VN-Index", "ok": True, "price": 1250.45, "pct_change": 0.62, "rsi14": 54.2}],
            {"ok": True, "price": 96420.5, "pct_24h": 1.45, "rsi14": 56.3},
            31,
            15,
            stage_status=MarketStageStatus(),
        )
        self.assertIn("Nấc 0", hb_stage0)

        active = MarketStageStatus(
            buy_stage=1,
            buy_name="Nấc 1 — Wash-out rút chân",
            buy_action="Giải ngân thăm dò 30% vốn",
            buy_reasons=["Rút chân mạnh"],
            vnindex_close=1185.0,
            vnindex_pct=0.25,
        )
        alert_msg = build_telegram_message(
            datetime(2026, 12, 10, 14, 25, tzinfo=tz), [], [], stage_status=active
        )
        self.assertIn("Nấc 1 — Wash-out rút chân", alert_msg)
        self.assertIn("30% vốn", alert_msg)

        with tempfile.TemporaryDirectory() as tmpdir:
            st = AlertState(Path(tmpdir) / "alert_state.json")
            t0 = datetime.now(timezone.utc) - timedelta(hours=1)
            self.assertTrue(st.can_send("VN:MARKET_STAGE:B1:S0", 180, now=t0))
            st.mark_sent("VN:MARKET_STAGE:B1:S0", now=t0)
            st.save()
            self.assertFalse(st.can_send("VN:MARKET_STAGE:B1:S0", 180, now=t0 + timedelta(minutes=60)))
            self.assertTrue(st.can_send("VN:MARKET_STAGE:B1:S0", 180, now=t0 + timedelta(minutes=190)))

        self.assertTrue(is_vn_trading_time(self.cfg, datetime(2026, 12, 10, 10, 15, tzinfo=tz)))
        self.assertTrue(is_heartbeat_window(self.cfg, datetime(2026, 12, 10, 15, 10, tzinfo=tz)))


if __name__ == "__main__":
    unittest.main()
