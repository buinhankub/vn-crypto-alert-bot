"""Kiểm thử đơn vị cho 3/3 Đáy/Đỉnh, Call Margin chéo (toàn TT & cấp DN), CCQ MA100W và điểm danh 15:10."""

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
    detect_corporate_cross_margin_call,
    detect_crypto_cross_margin_call,
    detect_vn_cross_margin_call,
    evaluate_fund_ma_signal,
    evaluate_symbol_signals,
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
        # Kịch bản 1: NVL nhốt sàn trắng bên mua 2 phiên liên tiếp + PDR giảm sâu cùng hệ sinh thái BĐS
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
            {
                "symbol": "VCB",
                "price": 91.0,
                "pct_change": -0.5,
                "pct_change_5d": -1.2,
                "consecutive_severe_days": 0,
                "consecutive_floor_days": 0,
                "vol_ratio": 1.0,
            },
        ]
        corp_alert = detect_corporate_cross_margin_call(snapshots_crisis, corp_cfg)
        self.assertIsNotNone(corp_alert)
        assert corp_alert is not None
        self.assertEqual(corp_alert.severity, "KHẨN CẤP")
        self.assertTrue(len(corp_alert.ecosystems_hit) >= 1)
        self.assertIn("NVL", corp_alert.affected_symbols)
        self.assertIn("PDR", corp_alert.affected_symbols)

        msg = build_telegram_message(
            datetime(2026, 12, 10, 14, 15, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh")),
            [],
            [],
            corporate_alerts=[corp_alert],
        )
        self.assertIn("CALL MARGIN CHÉO CẤP DOANH NGHIỆP", msg)
        self.assertIn("nhốt sàn trắng bên mua", msg)

        # Kịch bản 2: Thị trường bình thường -> không cảnh báo
        snapshots_normal = [
            {
                "symbol": "NVL",
                "price": 12.0,
                "pct_change": -1.2,
                "pct_change_5d": -2.0,
                "consecutive_severe_days": 0,
                "consecutive_floor_days": 0,
                "vol_ratio": 0.9,
            },
            {
                "symbol": "VCB",
                "price": 92.0,
                "pct_change": 0.4,
                "pct_change_5d": 1.0,
                "consecutive_severe_days": 0,
                "consecutive_floor_days": 0,
                "vol_ratio": 1.1,
            },
        ]
        self.assertIsNone(detect_corporate_cross_margin_call(snapshots_normal, corp_cfg))

    def test_vn_cross_margin_call_detector(self) -> None:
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
        cm = detect_vn_cross_margin_call(idx_snaps, stock_snaps, self.cfg["vn_stock"]["cross_margin_call"])
        self.assertIsNotNone(cm)
        assert cm is not None
        self.assertEqual(cm.severity, "KHẨN CẤP")

    def test_crypto_cross_margin_call_detector(self) -> None:
        coin_snaps = [{"symbol": "BTCUSDT", "price": 82000.0, "pct_change": -3.8, "vol_ratio": 2.4}] + [
            {"symbol": f"ALT{i}USDT", "price": 10.0, "pct_change": -5.2, "vol_ratio": 2.2}
            for i in range(10)
        ]
        tickers_24h = {"BTCUSDT": {"priceChangePercent": -7.2}}
        for i in range(10):
            tickers_24h[f"ALT{i}USDT"] = {"priceChangePercent": -11.5 if i < 8 else -3.0}

        cm = detect_crypto_cross_margin_call(coin_snaps, tickers_24h, self.cfg["crypto"]["cross_margin_call"])
        self.assertIsNotNone(cm)
        assert cm is not None
        self.assertEqual(cm.severity, "KHẨN CẤP")

    def test_vn_trading_time_and_heartbeat_window(self) -> None:
        tz = ZoneInfo("Asia/Ho_Chi_Minh")
        self.assertTrue(is_vn_trading_time(self.cfg, datetime(2026, 11, 30, 10, 15, tzinfo=tz)))
        self.assertFalse(is_vn_trading_time(self.cfg, datetime(2026, 11, 30, 12, 15, tzinfo=tz)))
        self.assertTrue(is_vn_trading_time(self.cfg, datetime(2026, 11, 30, 14, 20, tzinfo=tz)))
        self.assertFalse(is_vn_trading_time(self.cfg, datetime(2026, 11, 29, 10, 15, tzinfo=tz)))

        self.assertFalse(is_heartbeat_window(self.cfg, datetime(2026, 11, 30, 15, 5, tzinfo=tz)))
        self.assertTrue(is_heartbeat_window(self.cfg, datetime(2026, 11, 30, 15, 10, tzinfo=tz)))
        self.assertTrue(is_heartbeat_window(self.cfg, datetime(2026, 11, 30, 15, 25, tzinfo=tz)))
        self.assertFalse(is_heartbeat_window(self.cfg, datetime(2026, 11, 30, 17, 0, tzinfo=tz)))

    def test_heartbeat_message_and_cooldown(self) -> None:
        tz = ZoneInfo("Asia/Ho_Chi_Minh")
        fund_snaps = [
            {"code": "VCBF-BCF", "ok": True, "nav": 36200.0, "ma_val": 38500.0, "ma_weeks": 200, "diff_pct": -5.97, "below_ma": True},
            {"code": "VCBF-MGF", "ok": True, "nav": 14500.0, "ma_val": 13900.0, "ma_weeks": 200, "diff_pct": 4.32, "below_ma": False},
            {"code": "VMEEF", "ok": True, "nav": 15200.0, "ma_val": None, "ma_weeks": 200, "weeks_count": 185, "diff_pct": None, "below_ma": False},
        ]
        hb_msg = build_heartbeat_message(
            datetime(2026, 11, 30, 15, 10, tzinfo=tz),
            [
                {"label": "VN-Index", "ok": True, "price": 1250.45, "pct_change": 0.62, "rsi14": 54.2},
                {"label": "VNMidcap", "ok": True, "price": 1890.12, "pct_change": -0.35, "rsi14": 48.7},
            ],
            {"ok": True, "price": 96420.5, "pct_24h": 1.45, "rsi14": 56.3},
            31,
            15,
            fund_items=fund_snaps,
        )
        for token in ("VN-Index", "VNMidcap", "BTC/USDT", "VCBF-BCF", "VCBF-MGF", "VMEEF", "DƯỚI MA200W"):
            self.assertIn(token, hb_msg)

        with tempfile.TemporaryDirectory() as tmpdir:
            st = AlertState(Path(tmpdir) / "alert_state.json")
            t0 = datetime.now(timezone.utc) - timedelta(hours=1)
            self.assertTrue(st.can_send("FUND:VCBF-BCF:BELOW_MA100W", 1440, now=t0))
            st.mark_sent("FUND:VCBF-BCF:BELOW_MA100W", now=t0)
            st.save()
            self.assertFalse(st.can_send("FUND:VCBF-BCF:BELOW_MA100W", 1440, now=t0 + timedelta(hours=12)))
            self.assertTrue(st.can_send("FUND:VCBF-BCF:BELOW_MA100W", 1440, now=t0 + timedelta(hours=25)))


if __name__ == "__main__":
    unittest.main()
