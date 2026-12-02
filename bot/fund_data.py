"""Lấy dữ liệu lịch sử NAV của Chứng chỉ quỹ mở Việt Nam (VCBF-BCF, VCBF-MGF, VMEEF...) từ Fmarket."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests

try:
    from curl_cffi import requests as cffi_requests
except Exception:  # pragma: no cover
    cffi_requests = None

logger = logging.getLogger(__name__)

FMARKET_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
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


def _post_json(
    url: str,
    payload: dict[str, Any],
    session: requests.Session | None = None,
    timeout: int = 20,
) -> tuple[int, Any, str]:
    """
    Gửi POST JSON ưu tiên dùng curl_cffi (impersonate Chrome vượt Cloudflare/WAF trên GitHub Actions),
    tự động dự phòng sang requests chuẩn. Trả về (status_code, json_data_or_None, error_text).
    """
    errors: list[str] = []

    if cffi_requests is not None:
        try:
            resp = cffi_requests.post(
                url,
                json=payload,
                headers=FMARKET_HEADERS,
                impersonate="chrome",
                timeout=timeout,
            )
            if resp.status_code == 200:
                return 200, resp.json(), ""
            errors.append(f"curl_cffi HTTP {resp.status_code}: {resp.text[:160]}")
        except Exception as exc:
            errors.append(f"curl_cffi err: {exc}")

    sess = session or requests.Session()
    try:
        resp = sess.post(url, json=payload, headers=FMARKET_HEADERS, timeout=timeout)
        if resp.status_code == 200:
            return 200, resp.json(), ""
        errors.append(f"requests HTTP {resp.status_code}: {resp.text[:160]}")
        return resp.status_code, None, " | ".join(errors)
    except Exception as exc:
        errors.append(f"requests err: {exc}")
        return 0, None, " | ".join(errors)


def _extract_rows_to_catalog(rows: list[dict[str, Any]], catalog: dict[str, dict[str, Any]]) -> None:
    for row in rows:
        if not isinstance(row, dict):
            continue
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


def fetch_fmarket_fund_catalog(
    session: requests.Session | None = None,
    timeout: int = 20,
    search_field: str = "",
) -> dict[str, dict[str, Any]]:
    """Lấy danh mục quỹ mở công khai trên Fmarket để ánh xạ mã quỹ -> productId."""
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
        "searchField": search_field,
        "isBuyByReward": False,
        "thirdAppIds": [],
    }
    catalog: dict[str, dict[str, Any]] = {}
    status, data, err = _post_json(url, payload, session=session, timeout=timeout)
    if status == 200 and isinstance(data, dict):
        rows = data.get("data", {}).get("rows", [])
        if isinstance(rows, list):
            _extract_rows_to_catalog(rows, catalog)
            logger.info("Fmarket catalog: tìm thấy %d quỹ (search='%s').", len(catalog), search_field)
            return catalog

    logger.warning("Không lấy được danh mục quỹ từ Fmarket (%s): %s", search_field or "all", err)
    return catalog


def _lookup_fund_meta(
    norm_code: str,
    catalog: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    if norm_code in catalog:
        return catalog[norm_code]
    for key, meta in catalog.items():
        if key.endswith(f"-{norm_code}") or norm_code.endswith(f"-{key}") or norm_code in key:
            return meta
    return None


def _parse_nav_rows(rows: Any) -> pd.DataFrame:
    if not rows or not isinstance(rows, list):
        return pd.DataFrame()
    records = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        nav_date = r.get("navDate") or r.get("date")
        nav_val = r.get("nav")
        if nav_date and nav_val is not None:
            records.append({"date": pd.to_datetime(nav_date), "nav": float(nav_val)})
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records).dropna(subset=["date", "nav"])
    return df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)


def fetch_fund_nav_history(
    fund_code: str,
    catalog: dict[str, dict[str, Any]] | None = None,
    session: requests.Session | None = None,
    timeout: int = 20,
) -> pd.DataFrame:
    """
    Lấy toàn bộ lịch sử NAV của một Chứng chỉ quỹ mở (cột: ['date', 'nav']).
    Thử nhiều dạng payload Fmarket (isAllData=1 / fromDate-toDate YYYYMMDD) kèm log chi tiết nếu lỗi.
    """
    norm_code = normalize_fund_code(fund_code)
    cat = catalog if catalog is not None else fetch_fmarket_fund_catalog(session, timeout=timeout)
    fund_meta = _lookup_fund_meta(norm_code, cat)

    # Nếu chưa thấy trong danh mục tổng, thử tìm trực tiếp theo searchField
    if not fund_meta:
        sub_cat = fetch_fmarket_fund_catalog(session, timeout=timeout, search_field=norm_code)
        fund_meta = _lookup_fund_meta(norm_code, sub_cat)

    if not fund_meta or not fund_meta.get("id"):
        logger.warning("Fmarket không tìm thấy productId cho mã CCQ %s (chuẩn hóa: %s).", fund_code, norm_code)
        return pd.DataFrame()

    product_id = int(fund_meta["id"])
    today_str = datetime.now(timezone.utc).strftime("%Y%m%d")
    url = "https://api.fmarket.vn/res/product/get-nav-history"

    # Thử lần lượt các biến thể payload mà Fmarket chấp nhận (tránh lỗi 400 do fromDate=null hoặc thiếu navPeriod)
    payload_variants = [
        {
            "isAllData": 1,
            "productId": product_id,
            "fromDate": None,
            "toDate": today_str,
            "navPeriod": "navToBeginning",
        },
        {
            "isAllData": 0,
            "productId": product_id,
            "fromDate": "20140101",
            "toDate": today_str,
            "navPeriod": "navToBeginning",
        },
        {
            "isAllData": 1,
            "productId": product_id,
            "fromDate": "20140101",
            "toDate": today_str,
        },
    ]

    last_err = ""
    for idx, payload in enumerate(payload_variants, start=1):
        status, body, err = _post_json(url, payload, session=session, timeout=timeout)
        if status == 200 and isinstance(body, dict):
            df = _parse_nav_rows(body.get("data"))
            if not df.empty:
                logger.info("Fmarket NAV %s (id=%d): lấy được %d ngày dữ liệu (variant %d).", norm_code, product_id, len(df), idx)
                return df
            last_err = f"HTTP 200 nhưng data rỗng (variant {idx})"
        else:
            last_err = err or f"HTTP {status} (variant {idx})"

    logger.warning("Lỗi lấy lịch sử NAV Fmarket cho CCQ %s (id=%d): %s", norm_code, product_id, last_err)
    return pd.DataFrame()
