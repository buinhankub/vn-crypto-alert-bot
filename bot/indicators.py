"""Tính toán chỉ báo kỹ thuật thuần Pandas/NumPy & gom nến khung Tuần (1W) / Khung Tháng (1M)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """
    Chuyển đổi DataFrame nến ngày (['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    sang khung Tuần ('1W') hoặc khung Tháng ('1M').
    """
    if df is None or df.empty:
        return pd.DataFrame()

    tf = timeframe.strip().upper()
    if tf in {"D", "1D"}:
        return df.copy()

    rule_map = {
        "W": "W-FRI",
        "1W": "W-FRI",
        "M": "ME",
        "1M": "ME",
    }
    rule = rule_map.get(tf)
    if not rule:
        return df.copy()

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["timestamp", "open", "high", "low", "close"]).sort_values("timestamp")
    if work.empty:
        return pd.DataFrame()

    resampled = (
        work.set_index("timestamp")
        .resample(rule)
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    return resampled


def compute_indicators(df: pd.DataFrame, min_bars: int = 24) -> pd.DataFrame:
    """
    Nhận DataFrame chuẩn với các cột: ['timestamp', 'open', 'high', 'low', 'close', 'volume'].
    Trả về bản sao đã bổ sung:
      - rsi14: RSI(14) theo chuẩn Wilder smoothing
      - ema20, ema50: Đường trung bình hàm mũ
      - ema20_dist_pct: % chênh lệch giá đóng cửa so với EMA20
      - bb_mid, bb_upper, bb_lower, bb_pct_b: Bollinger Bands (20, 2.0) & %B
      - macd, macd_signal, macd_hist: MACD (12, 26, 9)
      - vol_ma20, vol_ratio: Khối lượng trung bình 20 nến & tỷ lệ Vol/MA20
      - pct_change: % thay đổi giá so với nến liền trước
      - lower_wick_ratio, upper_wick_ratio: Tỷ lệ râu nến rút chân / râu nến trên
    """
    if df is None or len(df) < min_bars:
        return pd.DataFrame()

    out = df.copy()
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(out) < min_bars:
        return pd.DataFrame()

    close = out["close"]
    high = out["high"]
    low = out["low"]
    open_ = out["open"]
    volume = out["volume"].fillna(0.0)

    # 1. RSI(14) — Wilder's smoothing
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi14"] = 100.0 - (100.0 / (1.0 + rs))
    out["rsi14"] = out["rsi14"].fillna(50.0)

    # 2. EMA20, EMA50 & khoảng cách tới EMA20 (%)
    out["ema20"] = close.ewm(span=20, adjust=False).mean()
    out["ema50"] = close.ewm(span=50, adjust=False).mean()
    out["ema20_dist_pct"] = ((close - out["ema20"]) / out["ema20"].replace(0.0, np.nan)) * 100.0

    # 3. Bollinger Bands (20, 2.0)
    bb_mid = close.rolling(window=20, min_periods=20).mean()
    bb_std = close.rolling(window=20, min_periods=20).std(ddof=0)
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std
    bb_width = (out["bb_upper"] - out["bb_lower"]).replace(0.0, np.nan)
    out["bb_pct_b"] = (close - out["bb_lower"]) / bb_width

    # 4. MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # 5. Khối lượng so với MA20
    out["vol_ma20"] = volume.rolling(window=20, min_periods=10).mean()
    out["vol_ratio"] = volume / out["vol_ma20"].replace(0.0, np.nan)
    out["vol_ratio"] = out["vol_ratio"].fillna(1.0)

    # 6. % thay đổi so với phiên/nến trước
    out["pct_change"] = close.pct_change() * 100.0

    # 7. Tỷ lệ râu nến (đo lực rút chân bắt đáy / áp lực chốt lời đỉnh)
    candle_range = (high - low).replace(0.0, np.nan)
    body_low = np.minimum(open_, close)
    body_high = np.maximum(open_, close)
    out["lower_wick_ratio"] = ((body_low - low) / candle_range).fillna(0.0).clip(0.0, 1.0)
    out["upper_wick_ratio"] = ((high - body_high) / candle_range).fillna(0.0).clip(0.0, 1.0)

    return out


def has_bullish_rsi_divergence(df: pd.DataFrame, lookback: int = 12) -> bool:
    """Phát hiện phân kỳ dương RSI: giá tạo đáy thấp hơn nhưng RSI tạo đáy cao hơn."""
    if len(df) < lookback + 5:
        return False
    recent = df.tail(lookback)
    prior = recent.iloc[:-3]
    if prior.empty:
        return False
    last_close = float(recent["close"].iloc[-1])
    last_rsi = float(recent["rsi14"].iloc[-1])
    min_prior_idx = prior["close"].idxmin()
    prior_low_close = float(df.loc[min_prior_idx, "close"])
    prior_low_rsi = float(df.loc[min_prior_idx, "rsi14"])
    return last_close <= prior_low_close * 1.005 and last_rsi > prior_low_rsi + 2.0


def has_bearish_rsi_divergence(df: pd.DataFrame, lookback: int = 12) -> bool:
    """Phát hiện phân kỳ âm RSI: giá tạo đỉnh cao hơn nhưng RSI tạo đỉnh thấp hơn."""
    if len(df) < lookback + 5:
        return False
    recent = df.tail(lookback)
    prior = recent.iloc[:-3]
    if prior.empty:
        return False
    last_close = float(recent["close"].iloc[-1])
    last_rsi = float(recent["rsi14"].iloc[-1])
    max_prior_idx = prior["close"].idxmax()
    prior_high_close = float(df.loc[max_prior_idx, "close"])
    prior_high_rsi = float(df.loc[max_prior_idx, "rsi14"])
    return last_close >= prior_high_close * 0.995 and last_rsi < prior_high_rsi - 2.0
