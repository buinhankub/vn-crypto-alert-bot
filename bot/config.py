"""Nạp cấu hình từ config.yaml và kiểm tra khung giờ giao dịch / điểm danh Việt Nam."""

from __future__ import annotations

from datetime import datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def get_now(tz_name: str = "Asia/Ho_Chi_Minh") -> datetime:
    return datetime.now(ZoneInfo(tz_name))


def _parse_hhmm(value: str) -> time:
    hour_str, minute_str = value.strip().split(":")
    return time(int(hour_str), int(minute_str))


def is_vn_trading_time(config: dict[str, Any], now: datetime | None = None) -> bool:
    """Kiểm tra hiện tại có nằm trong khung giờ giao dịch CKVN (T2–T6, GMT+7) không."""
    tz_name = config.get("timezone", "Asia/Ho_Chi_Minh")
    current = now or get_now(tz_name)

    # Thứ 7 (5) và Chủ nhật (6) nghỉ giao dịch
    if current.weekday() >= 5:
        return False

    sessions = config.get("vn_stock", {}).get(
        "trading_sessions", [["09:00", "11:35"], ["13:00", "15:05"]]
    )
    current_t = current.time()
    for start_str, end_str in sessions:
        if _parse_hhmm(start_str) <= current_t <= _parse_hhmm(end_str):
            return True
    return False


def is_heartbeat_window(config: dict[str, Any], now: datetime | None = None) -> bool:
    """Kiểm tra hiện tại có nằm trong khung giờ gửi tin nhắn điểm danh hằng ngày (15:10–16:30 GMT+7) không."""
    hb = config.get("daily_heartbeat", {})
    if not hb.get("enabled", True):
        return False

    tz_name = config.get("timezone", "Asia/Ho_Chi_Minh")
    current = now or get_now(tz_name)
    start_t = _parse_hhmm(str(hb.get("send_after", "15:10")))
    end_t = _parse_hhmm(str(hb.get("send_before", "16:30")))
    return start_t <= current.time() <= end_t
