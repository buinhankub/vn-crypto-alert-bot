"""Quản lý trạng thái chống spam (cooldown) được cache giữa các phiên chạy GitHub Actions."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path


class AlertState:
    def __init__(self, state_path: str | Path = "state/alert_state.json") -> None:
        self.path = Path(state_path)
        self.data: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self.data = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Dọn các bản ghi cũ hơn 7 ngày để tệp luôn nhỏ gọn
        cutoff = datetime.now(timezone.utc) - timedelta(days=7)
        cleaned: dict[str, str] = {}
        for k, v in self.data.items():
            try:
                ts = datetime.fromisoformat(v)
                if ts >= cutoff:
                    cleaned[k] = v
            except ValueError:
                continue
        self.data = cleaned
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def can_send(self, key: str, cooldown_minutes: int, now: datetime | None = None) -> bool:
        current = now or datetime.now(timezone.utc)
        last_iso = self.data.get(key)
        if not last_iso:
            return True
        try:
            last_dt = datetime.fromisoformat(last_iso)
        except ValueError:
            return True
        return (current - last_dt) >= timedelta(minutes=cooldown_minutes)

    def mark_sent(self, key: str, now: datetime | None = None) -> None:
        current = now or datetime.now(timezone.utc)
        self.data[key] = current.isoformat()
