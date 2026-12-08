"""Build a labeled ML dataset from the live 4h trend strategy signals.

Reproduces EXACTLY the entries the live strategy takes (no lookahead during
signal detection) and labels them via triple-barrier on the forward 1h path.

Public API
----------
build_events(data, funding, cfg, base_tf, entry_tf, max_hold_bars) -> pd.DataFrame
base_rate(events) -> float
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.indicators import MIN_ROWS, indicator_frame, snapshot_from_row
from src.analysis.regime import detect_regime
from src.analysis.signal_generator import generate_signal
from src.models import Direction
from src.utils.logger import get_logger

log = get_logger("ml.dataset")

# Required columns for the output events DataFrame (contract)
_EVENT_COLS = [
    "symbol",       # str
    "entry_time",   # int epoch ms = 4h candle close_time when signal fired
    "entry_price",  # float
    "stop_price",   # float
    "direction",    # str "LONG" | "SHORT"
    "r_distance",   # float = abs(entry_price - stop_price)
    "label",        # int 0 / 1
    "label_time",   # int ms = when +1R / -1R resolved
    "tier",         # int
]


def _latest_idx_before(arr: np.ndarray, val: int) -> int:
    """Return the index of the largest element in sorted arr that is <= val.

    Returns -1 when every element is greater than val.
    Uses np.searchsorted for O(log n).
    """
    pos = int(np.searchsorted(arr, val, side="right")) - 1
    return pos


def _label_triple_barrier(
    fwd_close_times: np.ndarray,  # int ms, sorted ascending
    fwd_highs: np.ndarray,
    fwd_lows: np.ndarray,
    entry: float,
    r: float,
    direction: Direction,
    max_hold_bars: int,
) -> tuple[int, int]:
    """Walk the forward 1h path and apply triple-barrier labeling.

    Parameters
    ----------
    fwd_close_times : sorted int ms array of 1h bar close_times AFTER entry
    fwd_highs / fwd_lows : matching high/low arrays
    entry : entry price
    r : abs risk distance (1R)
    direction : LONG or SHORT
    max_hold_bars : timeout length in 1h bars

    Returns
    -------
    (label, label_time_ms)
        label = 1 if +1R hit first, 0 if -1R hit first or timeout.
        label_time = close_time ms of the bar that resolved the position.

    Label rule
    ----------
    LONG:
        +1R barrier : bar HIGH  >= entry + r
        -1R barrier : bar LOW   <= entry - r
    SHORT:
        +1R barrier : bar LOW   <= entry - r
        -1R barrier : bar HIGH  >= entry + r

    Same-candle tie-break (conservative):
        If a bar simultaneously crosses BOTH barriers, assume the STOP
        (-1R) hit first → label = 0.
    """
    n = min(len(fwd_close_times), max_hold_bars)
    if n == 0:
        return 0, 0

    target: float
    stop: float
    if direction is Direction.LONG:
        target = entry + r   # +1R
        stop   = entry - r   # -1R
    else:
        target = entry - r   # +1R (SHORT profit)
        stop   = entry + r   # -1R (SHORT stop)

    for i in range(n):
        high = float(fwd_highs[i])
        low  = float(fwd_lows[i])
        t_ms = int(fwd_close_times[i])

        if direction is Direction.LONG:
            hit_target = high >= target
            hit_stop   = low  <= stop
        else:  # SHORT
            hit_target = low  <= target
            hit_stop   = high >= stop

        # Tie-break: same candle crosses both → stop wins (conservative → label 0)
        if hit_stop:
            return 0, t_ms
        if hit_target:
            return 1, t_ms

    # Timeout: neither barrier hit within max_hold_bars
    last_t = int(fwd_close_times[n - 1])
    return 0, last_t


def build_events(
    data: dict,
    funding: dict,
    cfg: dict,
    base_tf: str = "4h",
    entry_tf: str = "1h",
    max_hold_bars: int = 48,
) -> pd.DataFrame:
    """Build the labeled event dataset by replaying the live strategy signal logic.

    Entry detection (steps 1-3) is strictly no-lookahead: only bars with
    close_time <= t are visible when checking for a signal at bar t.
    Labeling (step 4) legitimately uses forward bars — they are the ML target.

    Parameters
    ----------
    data : dict[symbol] = {"4h": df, "1h": df}
        DataFrames with columns: open_time, open, high, low, close, volume,
        close_time (all datetime tz-aware UTC), quote_volume, trades,
        taker_buy_base, taker_buy_quote.
    funding : dict[symbol] = DataFrame(fundingTime[int ms], fundingRate[float])
    cfg : strategy config dict (should have enable_mean_reversion=False,
          entry_timeframe="1h")
    base_tf : base timeframe key in data[symbol] (default "4h")
    entry_tf : entry trigger timeframe key in data[symbol] (default "1h")
    max_hold_bars : number of entry_tf bars to look forward for labeling

    Returns
    -------
    pd.DataFrame with columns matching _EVENT_COLS, sorted by entry_time.
    """
    rows: list[dict] = []

    for symbol, tfs in data.items():
        df_base = tfs.get(base_tf)
        df_entry = tfs.get(entry_tf)
        if df_base is None or df_entry is None:
            log.warning("build_events [%s]: missing %s or %s data — skipped",
                        symbol, base_tf, entry_tf)
            continue

        if len(df_base) < MIN_ROWS:
            log.warning("build_events [%s]: only %d %s bars < MIN_ROWS=%d — skipped",
                        symbol, len(df_base), base_tf, MIN_ROWS)
            continue

        tier = int(cfg.get("tier", 1))

        # ── Precompute indicator frames ──────────────────────────────────────
        log.debug("build_events [%s]: computing indicator frames", symbol)
        idf_base  = indicator_frame(df_base)
        idf_entry = indicator_frame(df_entry)

        # ── Convert close_time to sorted int-ms arrays (for searchsorted) ──
        base_ct_ms  = df_base["close_time"].values.astype("int64") // 1_000_000
        entry_ct_ms = df_entry["close_time"].values.astype("int64") // 1_000_000

        # ── Funding rate lookup arrays ───────────────────────────────────────
        fund_df = funding.get(symbol)
        if fund_df is not None and len(fund_df) > 0:
            fund_times = fund_df["fundingTime"].values.astype("int64")
            fund_rates = fund_df["fundingRate"].values.astype("float64")
            # Ensure sorted by time
            sort_idx = np.argsort(fund_times)
            fund_times = fund_times[sort_idx]
            fund_rates = fund_rates[sort_idx]
        else:
            fund_times = np.array([], dtype="int64")
            fund_rates = np.array([], dtype="float64")

        # ── Forward path arrays for labeling (HIGH/LOW of entry_tf bars) ──
        entry_highs = df_entry["high"].values.astype("float64")
        entry_lows  = df_entry["low"].values.astype("float64")

        # ── One-position-per-symbol state ───────────────────────────────────
        open_until_ms: int = -1   # label_time of the currently open position

        # ── Step over base_tf bars from MIN_ROWS onward ─────────────────────
        for bar_idx in range(MIN_ROWS, len(df_base)):
            t_ms = int(base_ct_ms[bar_idx])   # 4h bar close_time in ms

            # One-open-position rule: skip until previous position resolves
            if open_until_ms >= t_ms:
                continue

            # ── Build no-lookahead snapshots ─────────────────────────────────
            # base_tf snapshot: latest bar with close_time <= t_ms
            b_idx = _latest_idx_before(base_ct_ms, t_ms)
            if b_idx < 0:
                continue
            snap_base = snapshot_from_row(idf_base.iloc[b_idx], t_ms)
            if snap_base is None:
                continue

            # entry_tf snapshot: latest bar with close_time <= t_ms
            e_idx = _latest_idx_before(entry_ct_ms, t_ms)
            if e_idx < 0:
                continue
            snap_entry = snapshot_from_row(idf_entry.iloc[e_idx], t_ms)
            if snap_entry is None:
                continue

            snapshots = {base_tf: snap_base, entry_tf: snap_entry}

            # ── Funding rate at t ─────────────────────────────────────────────
            if len(fund_times) > 0:
                f_idx = _latest_idx_before(fund_times, t_ms)
                funding_rate = float(fund_rates[f_idx]) if f_idx >= 0 else 0.0
            else:
                funding_rate = 0.0

            # ── Regime detection ──────────────────────────────────────────────
            regime = detect_regime(snapshots, cfg, funding_rate)

            # ── Signal generation (entry check uses ONLY data up to t) ───────
            sig = generate_signal(
                symbol, snapshots, regime, funding_rate,
                None,   # oi_bias
                cfg,
                tier,
            )
            if sig is None:
                continue

            entry_price = float(sig.entry)
            stop_price  = float(sig.stop)
            r           = abs(entry_price - stop_price)
            direction   = sig.direction

            # ── Triple-barrier labeling (LEGITIMATELY uses forward bars) ─────
            # Find first 1h bar with close_time > t_ms
            first_fwd = int(np.searchsorted(entry_ct_ms, t_ms, side="right"))
            if first_fwd >= len(entry_ct_ms):
                # No forward bars available → timeout label
                label, label_time = 0, t_ms
            else:
                fwd_cts  = entry_ct_ms[first_fwd:]
                fwd_high = entry_highs[first_fwd:]
                fwd_low  = entry_lows[first_fwd:]
                label, label_time = _label_triple_barrier(
                    fwd_cts, fwd_high, fwd_low,
                    entry_price, r, direction, max_hold_bars,
                )

            if label_time == 0:
                label_time = t_ms   # fallback: no bars at all

            open_until_ms = label_time

            rows.append({
                "symbol":      symbol,
                "entry_time":  t_ms,
                "entry_price": entry_price,
                "stop_price":  stop_price,
                "direction":   direction.value,
                "r_distance":  r,
                "label":       int(label),
                "label_time":  int(label_time),
                "tier":        int(sig.tier),
            })

    if not rows:
        return pd.DataFrame(columns=_EVENT_COLS)

    events = pd.DataFrame(rows, columns=_EVENT_COLS)
    events.sort_values("entry_time", inplace=True)
    events.reset_index(drop=True, inplace=True)
    log.info(
        "build_events: %d events, %d symbols, base_rate=%.3f",
        len(events),
        events["symbol"].nunique(),
        events["label"].mean() if len(events) > 0 else float("nan"),
    )
    return events


def base_rate(events: pd.DataFrame) -> float:
    """Return the fraction of events that are label=1 (mean of label column)."""
    if events.empty:
        return float("nan")
    return float(events["label"].mean())
