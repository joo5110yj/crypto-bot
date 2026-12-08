"""ML feature builder for the entry classifier (Phase A).

Builds a normalized feature matrix from EVENTS + raw market data.
One row per event; all features are normalized (no raw prices/volumes).

SKIPPED (data unavailable for 3-year backtest):
  - open_interest_pct_change: Binance retains only ~30d of OI history.
  - mark_vs_last_basis: No historical mark/last spread in klines or funding.

NaN policy: insufficient lead-in bars → fill 0.0 (not NaN). Dataset builder
should avoid early events, but this prevents downstream model failures.

ATR normalization: if ATR is zero/NaN the feature is 0.0.
Funding rate: kept as raw float (typically ±0.0001..±0.003); already
dimensionless. Z-score at training time if desired.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from src.analysis.indicators import indicator_frame
from src.utils.logger import get_logger

log = get_logger("ml.features")

# ---------------------------------------------------------------------------
# Public contract
# ---------------------------------------------------------------------------

CANDIDATE_FEATURES: list[str] = [
    # Log-returns (1h frame)
    "logret_1",
    "logret_3",
    "logret_5",
    # Candle body/range ratio (1h frame)
    "body_ratio_last",
    "body_ratio_mean3",
    # Distance from EMA (1h frame, ATR-relative)
    "dist_ema21_atr",
    "dist_ema50_atr",
    # MACD histogram (1h frame, ATR-relative + slope)
    "macd_hist_norm",
    "macd_hist_slope_norm",
    # ADX (1h frame, scaled /100)
    "adx_scaled",
    # Taker buy/sell delta (1h frame)
    "taker_delta_last",
    "taker_delta_cum5",
    # Volume ratio (1h frame, log)
    "vol_ratio_log",
    # Funding rate
    "funding_rate",
    # BTC cross-asset features (4h frame)
    "btc_adx_scaled",
    "btc_ema_stack_dir",
    # Temporal features
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

_N_FEATURES = len(CANDIDATE_FEATURES)
_FUNDING_FILL = 0.0  # neutral funding if no record found


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_divide(num: float, denom: float) -> float:
    """Return num/denom, or 0.0 if denom is zero/NaN."""
    if denom == 0.0 or not math.isfinite(denom) or math.isnan(denom):
        return 0.0
    result = num / denom
    return result if math.isfinite(result) else 0.0


def _clip_finite(v: float, lo: float = -10.0, hi: float = 10.0) -> float:
    """Clip to [lo, hi] and guarantee finite."""
    if not math.isfinite(v):
        return 0.0
    return max(lo, min(hi, v))


def _slice_df(df: pd.DataFrame, entry_time_ms: int) -> pd.DataFrame:
    """Return only bars with close_time (int ms) <= entry_time_ms.

    close_time may be datetime[tz=UTC] or int ms; we normalise to int.
    """
    ct = df["close_time"]
    if pd.api.types.is_datetime64_any_dtype(ct):
        ct_ms = ct.astype("int64") // 1_000_000
    else:
        ct_ms = ct.astype("int64")
    mask = ct_ms <= entry_time_ms
    return df.loc[mask].reset_index(drop=True)


def _indicator_at(df: pd.DataFrame, entry_time_ms: int) -> pd.Series | None:
    """Compute indicator_frame for *df* up to entry_time_ms; return last row."""
    sliced = _slice_df(df, entry_time_ms)
    if len(sliced) < 30:  # absolute minimum for any indicator
        return None
    try:
        idf = indicator_frame(sliced)
    except Exception as exc:  # noqa: BLE001
        log.debug("indicator_frame failed: %s", exc)
        return None
    # Drop leading NaN rows; return the last row
    last = idf.iloc[-1]
    return last


def _funding_at(funding_df: pd.DataFrame, entry_time_ms: int) -> float:
    """Return the most-recent funding rate with fundingTime <= entry_time_ms."""
    if funding_df is None or len(funding_df) == 0:
        return _FUNDING_FILL
    ft = funding_df["fundingTime"]
    if pd.api.types.is_datetime64_any_dtype(ft):
        ft_ms = ft.astype("int64") // 1_000_000
    else:
        ft_ms = ft.astype("int64")
    valid = funding_df.loc[ft_ms <= entry_time_ms]
    if len(valid) == 0:
        return _FUNDING_FILL
    return float(valid["fundingRate"].iloc[-1])


def _logret(closes: pd.Series, n: int) -> float:
    """log(close_t / close_{t-n}) using the last entry in closes."""
    if len(closes) <= n:
        return 0.0
    c_now = float(closes.iloc[-1])
    c_prev = float(closes.iloc[-1 - n])
    if c_prev <= 0 or c_now <= 0:
        return 0.0
    return _clip_finite(math.log(c_now / c_prev), -2.0, 2.0)


def _body_ratio(df_slice: pd.DataFrame, n: int = 1) -> float:
    """Mean candle body/range ratio over the last n bars."""
    if len(df_slice) < n:
        return 0.0
    last_n = df_slice.iloc[-n:]
    ratios = []
    for _, row in last_n.iterrows():
        rng = float(row["high"]) - float(row["low"])
        body = abs(float(row["close"]) - float(row["open"]))
        ratios.append(_safe_divide(body, rng))
    return float(np.mean(ratios)) if ratios else 0.0


def _taker_delta(df_slice: pd.DataFrame, n: int = 1) -> float:
    """Taker buy/sell delta, bounded -1..1.

    For n=1: (2*taker_buy_base - volume) / volume at last bar.
    For n>1: sum(2*taker_buy_base - volume) / sum(volume) over last n bars.
    """
    if len(df_slice) < n:
        return 0.0
    last_n = df_slice.iloc[-n:]
    total_vol = last_n["volume"].astype(float).sum()
    total_buy = last_n["taker_buy_base"].astype(float).sum()
    delta = _safe_divide(2 * total_buy - total_vol, total_vol)
    return max(-1.0, min(1.0, delta))


def _btc_features(data: dict, entry_time_ms: int) -> tuple[float, float]:
    """Return (btc_adx_scaled, btc_ema_stack_dir) using 4h BTC data."""
    btc_df = data.get("BTCUSDT", {}).get("4h")
    if btc_df is None or len(btc_df) == 0:
        return 0.0, 0.0
    row = _indicator_at(btc_df, entry_time_ms)
    if row is None:
        return 0.0, 0.0
    adx_val = row.get("adx", float("nan"))
    adx_scaled = _safe_divide(float(adx_val) if math.isfinite(float(adx_val)) else 0.0, 100.0)

    ema9 = row.get("ema_9", float("nan"))
    ema21 = row.get("ema_21", float("nan"))
    ema50 = row.get("ema_50", float("nan"))
    try:
        if math.isfinite(ema9) and math.isfinite(ema21) and math.isfinite(ema50):
            if ema9 > ema21 > ema50:
                ema_dir = 1.0
            elif ema9 < ema21 < ema50:
                ema_dir = -1.0
            else:
                ema_dir = 0.0
        else:
            ema_dir = 0.0
    except (TypeError, ValueError):
        ema_dir = 0.0
    return float(adx_scaled), float(ema_dir)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_feature_matrix(
    events: pd.DataFrame,
    data: dict,
    funding: dict,
    cfg: dict,
    base_tf: str = "4h",
    entry_tf: str = "1h",
) -> pd.DataFrame:
    """Build a normalized feature matrix; one row per event.

    Parameters
    ----------
    events:
        DataFrame with columns: symbol, entry_time (int epoch ms), entry_price,
        stop_price, direction, r_distance, label, label_time, tier.
    data:
        Dict: data[symbol] = {"4h": df, "1h": df}. Each df must contain columns
        open_time, open, high, low, close, volume, close_time (tz-aware UTC
        datetime or int ms), taker_buy_base, taker_buy_quote.
    funding:
        Dict: funding[symbol] = DataFrame with columns fundingTime (int ms) and
        fundingRate (float).
    cfg:
        Strategy config dict (unused here; reserved for future parameters).
    base_tf:
        Base timeframe key in data (default "4h"); used for BTC cross-asset.
    entry_tf:
        Entry timeframe key in data (default "1h"); used for most features.

    Returns
    -------
    pd.DataFrame with shape (len(events), len(CANDIDATE_FEATURES)), indexed same
    as events, columns == CANDIDATE_FEATURES. No NaN or inf values.
    """
    rows = []
    for _, ev in events.iterrows():
        symbol: str = str(ev["symbol"])
        entry_time_ms: int = int(ev["entry_time"])

        row = _build_single(symbol, entry_time_ms, data, funding)
        rows.append(row)

    result = pd.DataFrame(rows, columns=CANDIDATE_FEATURES, index=events.index)
    # Final safety pass: replace any residual NaN/inf with 0
    result = result.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return result


def _build_single(
    symbol: str,
    entry_time_ms: int,
    data: dict,
    funding: dict,
) -> list[float]:
    """Compute all CANDIDATE_FEATURES for one event. Returns a list of floats."""
    sym_data = data.get(symbol, {})
    df_1h = sym_data.get("1h")
    df_1h_sliced = _slice_df(df_1h, entry_time_ms) if df_1h is not None else pd.DataFrame()

    # ---- indicator row ----
    ind_row = _indicator_at(df_1h, entry_time_ms) if df_1h is not None else None

    # ---- helper values ----
    closes_1h = df_1h_sliced["close"].astype(float) if len(df_1h_sliced) > 0 else pd.Series([], dtype=float)
    atr = 0.0
    if ind_row is not None:
        atr_raw = ind_row.get("atr", float("nan"))
        if math.isfinite(float(atr_raw)):
            atr = float(atr_raw)

    # ------------------------------------------------------------------ #
    # 1. Log-returns
    # ------------------------------------------------------------------ #
    logret_1 = _logret(closes_1h, 1)
    logret_3 = _logret(closes_1h, 3)
    logret_5 = _logret(closes_1h, 5)

    # ------------------------------------------------------------------ #
    # 2. Body/range ratio
    # ------------------------------------------------------------------ #
    body_ratio_last = _body_ratio(df_1h_sliced, 1)
    body_ratio_mean3 = _body_ratio(df_1h_sliced, 3)

    # ------------------------------------------------------------------ #
    # 3. Distance from EMA (ATR-relative)
    # ------------------------------------------------------------------ #
    dist_ema21 = 0.0
    dist_ema50 = 0.0
    if ind_row is not None and atr > 0.0:
        close_now = float(ind_row.get("close", 0.0))
        ema21 = ind_row.get("ema_21", float("nan"))
        ema50 = ind_row.get("ema_50", float("nan"))
        if math.isfinite(float(ema21)):
            dist_ema21 = _clip_finite(_safe_divide(close_now - float(ema21), atr))
        if math.isfinite(float(ema50)):
            dist_ema50 = _clip_finite(_safe_divide(close_now - float(ema50), atr))

    # ------------------------------------------------------------------ #
    # 4. MACD histogram (ATR-relative + slope)
    # ------------------------------------------------------------------ #
    macd_hist_norm = 0.0
    macd_hist_slope_norm = 0.0
    if ind_row is not None and atr > 0.0:
        hist = ind_row.get("macd_hist", float("nan"))
        if math.isfinite(float(hist)):
            macd_hist_norm = _clip_finite(_safe_divide(float(hist), atr))
        # slope: need the previous bar's hist
        if len(df_1h_sliced) >= 2:
            try:
                prev_ind = indicator_frame(df_1h_sliced)
                if len(prev_ind) >= 2:
                    hist_prev = float(prev_ind["macd_hist"].iloc[-2])
                    hist_now = float(prev_ind["macd_hist"].iloc[-1])
                    if math.isfinite(hist_prev) and math.isfinite(hist_now):
                        macd_hist_slope_norm = _clip_finite(
                            _safe_divide(hist_now - hist_prev, atr)
                        )
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ #
    # 5. ADX (scaled /100)
    # ------------------------------------------------------------------ #
    adx_scaled = 0.0
    if ind_row is not None:
        adx_raw = ind_row.get("adx", float("nan"))
        if math.isfinite(float(adx_raw)):
            adx_scaled = max(0.0, min(1.0, float(adx_raw) / 100.0))

    # ------------------------------------------------------------------ #
    # 6. Taker delta (last candle + cumulative 5)
    # ------------------------------------------------------------------ #
    taker_delta_last = _taker_delta(df_1h_sliced, 1)
    taker_delta_cum5 = _taker_delta(df_1h_sliced, 5)

    # ------------------------------------------------------------------ #
    # 7. Volume ratio (log)
    # ------------------------------------------------------------------ #
    vol_ratio_log = 0.0
    if ind_row is not None:
        vr = ind_row.get("vol_ratio", float("nan"))
        if math.isfinite(float(vr)) and float(vr) > 0:
            vol_ratio_log = _clip_finite(math.log(float(vr)), -4.0, 4.0)

    # ------------------------------------------------------------------ #
    # 8. Funding rate
    # ------------------------------------------------------------------ #
    fund_df = funding.get(symbol)
    funding_rate = _funding_at(fund_df, entry_time_ms)
    # Clamp to a reasonable range to prevent extreme outliers
    funding_rate = max(-0.05, min(0.05, funding_rate))

    # ------------------------------------------------------------------ #
    # 9. BTC cross-asset (4h)
    # ------------------------------------------------------------------ #
    if symbol == "BTCUSDT":
        # For BTC itself: use its own ADX/ema_stack on 4h
        btc_adx_scaled, btc_ema_stack_dir = _btc_features(data, entry_time_ms)
    else:
        btc_adx_scaled, btc_ema_stack_dir = _btc_features(data, entry_time_ms)

    # ------------------------------------------------------------------ #
    # 10. Temporal features
    # ------------------------------------------------------------------ #
    try:
        ts = pd.Timestamp(entry_time_ms, unit="ms", tz="UTC")
        hour = ts.hour
        dow = ts.dayofweek  # 0=Monday
        hour_sin = math.sin(2 * math.pi * hour / 24.0)
        hour_cos = math.cos(2 * math.pi * hour / 24.0)
        dow_sin = math.sin(2 * math.pi * dow / 7.0)
        dow_cos = math.cos(2 * math.pi * dow / 7.0)
    except Exception:  # noqa: BLE001
        hour_sin = hour_cos = dow_sin = dow_cos = 0.0

    return [
        logret_1, logret_3, logret_5,
        body_ratio_last, body_ratio_mean3,
        dist_ema21, dist_ema50,
        macd_hist_norm, macd_hist_slope_norm,
        adx_scaled,
        taker_delta_last, taker_delta_cum5,
        vol_ratio_log,
        funding_rate,
        btc_adx_scaled, btc_ema_stack_dir,
        hour_sin, hour_cos, dow_sin, dow_cos,
    ]


def prune_features(
    X_train: pd.DataFrame,
    y_train,
    top_k: int = 8,
) -> list[str]:
    """Rank features by importance on TRAIN ONLY and return the top_k names.

    Uses RandomForestClassifier.feature_importances_ by default. Falls back
    to mutual_info_classif if the RF encounters issues (e.g. constant labels).

    Parameters
    ----------
    X_train:
        Feature matrix (rows = samples, columns = CANDIDATE_FEATURES).
    y_train:
        Binary labels (0/1). Must have the same index / length as X_train.
    top_k:
        Number of top features to return (default 8).

    Returns
    -------
    List of feature names (subset of CANDIDATE_FEATURES), ordered by
    decreasing importance.
    """
    top_k = min(top_k, X_train.shape[1])
    feature_names = list(X_train.columns)

    try:
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_train.values, y_train)
        importances = rf.feature_importances_
    except Exception as exc:  # noqa: BLE001
        log.warning("RF feature importance failed (%s), falling back to MI", exc)
        importances = mutual_info_classif(
            X_train.values, y_train, random_state=42
        )

    ranked = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1],
        reverse=True,
    )
    return [name for name, _ in ranked[:top_k]]
