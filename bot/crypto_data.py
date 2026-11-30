"""Lấy dữ liệu thực Crypto từ Binance Public Market Data API (tránh lỗi chặn IP Mỹ HTTP 451)."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# data-api.binance.vision là endpoint chính thức chỉ đọc dữ liệu thị trường của Binance,
# không cần API key và hoạt động ổn định từ runner GitHub Actions (IP Mỹ).
BINANCE_BASE_URLS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api1.binance.com",
]


def _get_json_with_fallback(
    session: requests.Session,
    path: str,
    params: dict[str, Any] | None = None,
    timeout: int = 15,
) -> Any:
    last_err: Exception | None = None
    for base in BINANCE_BASE_URLS:
        url = f"{base}{path}"
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 451:
                logger.debug("Endpoint %s bị geo-block (451), chuyển nguồn dự phòng...", base)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            logger.debug("Lỗi gọi %s: %s", url, exc)
    if last_err:
        raise last_err
    raise RuntimeError(f"Tất cả endpoint Binance đều không khả dụng cho {path}")


def fetch_binance_klines(
    symbol: str,
    interval: str = "1h",
    limit: int = 120,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Lấy dữ liệu nến OHLCV của một cặp coin trên Binance Spot."""
    sess = session or requests.Session()
    try:
        raw = _get_json_with_fallback(
            sess,
            "/api/v3/klines",
            params={"symbol": symbol.upper(), "interval": interval, "limit": limit},
        )
    except Exception as exc:
        logger.warning("Không lấy được nến Binance cho %s: %s", symbol, exc)
        return pd.DataFrame()

    if not raw or not isinstance(raw, list):
        return pd.DataFrame()

    df = pd.DataFrame(
        [
            {
                "timestamp": pd.to_datetime(int(k[0]), unit="ms", utc=True),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
            }
            for k in raw
        ]
    )
    return df.sort_values("timestamp").reset_index(drop=True)


def fetch_binance_24h_tickers(
    symbols: list[str],
    session: requests.Session | None = None,
) -> dict[str, dict[str, float]]:
    """Lấy biến động 24h của danh sách cặp coin trên Binance để đo hiệu ứng Call Margin chéo."""
    sess = session or requests.Session()
    result: dict[str, dict[str, float]] = {}
    if not symbols:
        return result

    try:
        # Gọi 1 request duy nhất cho toàn bộ danh sách để tiết kiệm rate limit
        symbols_json = "[" + ",".join(f'"{s.upper()}"' for s in symbols) + "]"
        raw = _get_json_with_fallback(
            sess, "/api/v3/ticker/24hr", params={"symbols": symbols_json}
        )
        if isinstance(raw, list):
            for item in raw:
                sym = item.get("symbol")
                if sym:
                    result[sym] = {
                        "lastPrice": float(item.get("lastPrice", 0.0)),
                        "priceChangePercent": float(item.get("priceChangePercent", 0.0)),
                        "quoteVolume": float(item.get("quoteVolume", 0.0)),
                    }
    except Exception as exc:
        logger.warning("Không lấy được ticker 24h từ Binance: %s", exc)
    return result
