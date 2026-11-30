"""Lấy dữ liệu OHLCV thực của Chứng khoán Việt Nam (đa nguồn dự phòng tự động, không cần API key)."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

logger = logging.getLogger(__name__)

VN_INDEX_CODES = {
    "VNINDEX",
    "VN30",
    "VNMID",
    "VNMIDCAP",
    "VNSML",
    "VN100",
    "VNALL",
    "HNX",
    "HNX30",
    "UPCOM",
}

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://dchart.vndirect.com.vn/",
}


def _fetch_vndirect_dchart(
    session: requests.Session,
    symbol: str,
    resolution: str = "D",
    lookback_days: int = 120,
    timeout: int = 15,
) -> pd.DataFrame:
    """Nguồn 1: VNDirect dchart TradingView UDF API (hỗ trợ cả cổ phiếu & VNINDEX/VN30/VNMID)."""
    now_ts = int(time.time())
    from_ts = int((datetime.now(timezone.utc) - timedelta(days=lookback_days)).timestamp())
    url = "https://dchart-api.vndirect.com.vn/dchart/history"
    params = {
        "resolution": resolution,
        "symbol": symbol,
        "from": from_ts,
        "to": now_ts,
    }
    resp = session.get(url, params=params, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("s") != "ok" or not payload.get("t"):
        return pd.DataFrame()

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(payload["t"], unit="s", utc=True),
            "open": payload["o"],
            "high": payload["h"],
            "low": payload["l"],
            "close": payload["c"],
            "volume": payload.get("v", [0.0] * len(payload["t"])),
        }
    )
    return df.sort_values("timestamp").reset_index(drop=True)


def _fetch_vndirect_finfo(
    session: requests.Session,
    symbol: str,
    lookback_days: int = 120,
    timeout: int = 15,
) -> pd.DataFrame:
    """Nguồn 2 (dự phòng): VNDirect finfo-api v4 (dữ liệu nến ngày cho cổ phiếu & chỉ số)."""
    start_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    is_index = symbol.upper() in VN_INDEX_CODES
    if is_index:
        url = "https://finfo-api.vndirect.com.vn/v4/vnmarket_prices"
    else:
        url = "https://finfo-api.vndirect.com.vn/v4/stock_prices"

    params = {
        "sort": "date",
        "size": 200,
        "page": 1,
        "q": f"code:{symbol.upper()}~date:gte:{start_date}",
    }
    resp = session.get(url, params=params, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()
    rows = resp.json().get("data", [])
    if not rows:
        return pd.DataFrame()

    records = []
    for row in rows:
        records.append(
            {
                "timestamp": pd.to_datetime(row.get("date"), utc=True),
                "open": row.get("open", row.get("adOpen")),
                "high": row.get("high", row.get("adHigh")),
                "low": row.get("low", row.get("adLow")),
                "close": row.get("close", row.get("adClose")),
                "volume": row.get("nmVolume", row.get("volume", 0.0)),
            }
        )
    df = pd.DataFrame(records).dropna(subset=["timestamp", "close"])
    return df.sort_values("timestamp").reset_index(drop=True)


def _fetch_dnse_entrade(
    session: requests.Session,
    symbol: str,
    resolution: str = "1D",
    lookback_days: int = 120,
    timeout: int = 15,
) -> pd.DataFrame:
    """Nguồn 3 (dự phòng): DNSE / Entrade public OHLCV chart API."""
    now_ts = int(time.time())
    from_ts = int((datetime.now(timezone.utc) - timedelta(days=lookback_days)).timestamp())
    is_index = symbol.upper() in VN_INDEX_CODES
    endpoint = "index" if is_index else "stock"
    res_map = {"D": "1D", "1D": "1D", "60": "1H", "30": "30", "15": "15"}
    mapped_res = res_map.get(resolution.upper(), "1D")

    url = f"https://services.entrade.com.vn/chart-api/v2/ohlcs/{endpoint}"
    params = {
        "from": from_ts,
        "to": now_ts,
        "symbol": symbol.upper(),
        "resolution": mapped_res,
    }
    resp = session.get(url, params=params, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if not payload.get("t"):
        return pd.DataFrame()

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(payload["t"], unit="s", utc=True),
            "open": payload["o"],
            "high": payload["h"],
            "low": payload["l"],
            "close": payload["c"],
            "volume": payload.get("v", [0.0] * len(payload["t"])),
        }
    )
    return df.sort_values("timestamp").reset_index(drop=True)


def fetch_vn_ohlcv(
    symbol: str,
    resolution: str = "D",
    lookback_days: int = 120,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """
    Lấy dữ liệu nến OHLCV của cổ phiếu/chỉ số Việt Nam với cơ chế tự động chuyển nguồn dự phòng.
    Hỗ trợ tự động thử tên thay thế cho VNMidcap (VNMID <-> VNMIDCAP).
    """
    sess = session or requests.Session()
    sym_upper = symbol.upper()
    candidate_symbols = [sym_upper]
    if sym_upper == "VNMID":
        candidate_symbols.append("VNMIDCAP")
    elif sym_upper == "VNMIDCAP":
        candidate_symbols.append("VNMID")

    for cand in candidate_symbols:
        providers = [
            ("VNDirect-dchart", lambda c=cand: _fetch_vndirect_dchart(sess, c, resolution, lookback_days)),
            ("DNSE-Entrade", lambda c=cand: _fetch_dnse_entrade(sess, c, resolution, lookback_days)),
            ("VNDirect-finfo", lambda c=cand: _fetch_vndirect_finfo(sess, c, lookback_days)),
        ]
        for name, fn in providers:
            try:
                df = fn()
                if df is not None and len(df) >= 30:
                    return df
            except Exception as exc:
                logger.debug("Nguồn %s lỗi cho mã %s: %s", name, cand, exc)

    logger.warning("Không lấy được đủ dữ liệu nến cho mã CKVN: %s", symbol)
    return pd.DataFrame()
