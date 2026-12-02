"""Lấy dữ liệu lịch sử NAV của Chứng chỉ quỹ mở Việt Nam (VCBF-BCF, VCBF-MGF, VMEEF...) từ Fmarket."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

FMARKET_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Content-Type": "application/json",
    "Origin": "https://fmarket.vn",
    "Referer": "https://fmarket.vn/",
}

# Ánh xạ tự động các mã hay gõ nhầm sang mã chuẩn trên thị trường Việt Nam
FUND_CODE_ALIASES: dict[str, str] = {
    "VBCF-BCF": "VCBF-BCF",
    "VBCF-MGF": "VCBF-MGF",
    "VBCF-TBF": "VCBF-TBF",
    "VBCF-AIF": "VCBF-AIF",
    "VBCF-FIF": "VCBF-FIF",
    "VINACAPITAL-VMEEF": "VMEEF",
}


def normalize_fund_code(code: str) -> str:
    """Chuẩn hóa mã CCQ (ví dụ VBCF-BCF -> VCBF-BCF)."""
    cleaned = code.strip().upper()
    return FUND_CODE_ALIASES.get(cleaned, cleaned)


def fetch_fmarket_fund_catalog(
    session: requests.Session | None = None,
    timeout: int = 20,
) -> dict[str, dict[str, Any]]:
    """Lấy danh mục quỹ mở công khai trên Fmarket để ánh xạ mã quỹ -> productId."""
    sess = session or requests.Session()
    url = "https://api.fmarket.vn/res/products/filter"
    payload = {
        "types": ["NEW_FUND", "TRADING_FUND"],
        "issuerIds": [],
        "sortOrder": "DESC",
        "sortField": "navTo6Months",
        "page": 1,
        "pageSize": 100,
        "isIpo": False,
        "fundAssetTypes": [],
        "bondRemainPeriods": [],
        "searchField": "",
        "isBuyByReward": False,
        "thirdAppIds": [],
    }
    catalog: dict[str, dict[str, Any]] = {}
    try:
        resp = sess.post(url, json=payload, headers=FMARKET_HEADERS, timeout=timeout)
        resp.raise_for_status()
        rows = resp.json().get("data", {}).get("rows", [])
        for row in rows:
            short_name = str(row.get("shortName") or "").strip().upper()
            code = str(row.get("code") or "").strip().upper()
            info = {
                "id": row.get("id"),
                "shortName": short_name or code,
                "name": row.get("name", ""),
                "nav": row.get("nav"),
            }
            if short_name:
                catalog[short_name] = info
            if code and code not in catalog:
                catalog[code] = info
    except Exception as exc:
        logger.warning("Không lấy được danh mục quỹ từ Fmarket: %s", exc)
    return catalog


def fetch_fund_nav_history(
    fund_code: str,
    catalog: dict[str, dict[str, Any]] | None = None,
    session: requests.Session | None = None,
    timeout: int = 20,
) -> pd.DataFrame:
    """
    Lấy toàn bộ lịch sử NAV của một Chứng chỉ quỹ mở (cột: ['date', 'nav']).
    """
    sess = session or requests.Session()
    norm_code = normalize_fund_code(fund_code)
    cat = catalog if catalog is not None else fetch_fmarket_fund_catalog(sess, timeout=timeout)

    fund_meta = cat.get(norm_code)
    if not fund_meta:
        # Tìm khớp linh hoạt theo hậu tố (ví dụ VINACAPITAL-VMEEF vs VMEEF)
        for key, meta in cat.items():
            if key.endswith(f"-{norm_code}") or norm_code.endswith(f"-{key}"):
                fund_meta = meta
                break

    if not fund_meta or not fund_meta.get("id"):
        logger.warning("Không tìm thấy mã CCQ %s (chuẩn hóa: %s) trên Fmarket.", fund_code, norm_code)
        return pd.DataFrame()

    url = "https://api.fmarket.vn/res/product/get-nav-history"
    payload = {
        "isAllData": 1,
        "productId": fund_meta["id"],
        "fromDate": None,
        "toDate": None,
    }
    try:
        resp = sess.post(url, json=payload, headers=FMARKET_HEADERS, timeout=timeout)
        resp.raise_for_status()
        rows = resp.json().get("data", [])
        if not rows or not isinstance(rows, list):
            return pd.DataFrame()

        records = []
        for r in rows:
            nav_date = r.get("navDate")
            nav_val = r.get("nav")
            if nav_date and nav_val is not None:
                records.append({"date": pd.to_datetime(nav_date), "nav": float(nav_val)})

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records).dropna(subset=["date", "nav"])
        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        return df
    except Exception as exc:
        logger.warning("Lỗi lấy lịch sử NAV cho CCQ %s: %s", norm_code, exc)
        return pd.DataFrame()
