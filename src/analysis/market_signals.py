"""Market-wide regime signals for cross-sectional entry gating.

Two structurally distinct regime proxies, both computed on the 4h grid with
STRICTLY causal logic (no lookahead — each step uses only data available at
timestamp t, i.e. bars whose close_time <= t).

--- Signal 1: Cross-Sectional Return DISPERSION ---

Hypothesis: when symbols are moving differently from each other (high
dispersion), there is differentiation — some trending strongly up, others
strongly down. Trend-following thrives in this environment.  When dispersion
is low (all symbols moving together or all flat), there is no differentiation;
trend filters produce noise.

Definition at timestamp t:
  1. For each symbol i, compute the N-bar (dispersion_lookback) log-return:
       r_i(t) = log(close(t) / close(t-N))          [using 4h bars]
  2. Cross-sectional std (std across all symbols at time t):
       D(t) = std({r_i(t)})
  3. Rolling median of D over the past M bars (dispersion_median_window, default 60):
       med_D(t) = rolling_median(D, window=M)(t)     [only past values]
  4. Regime = HIGH (allow entries) when D(t) > med_D(t), else LOW (block entries).

No lookahead: log-returns use only the close at t and N bars earlier.
Rolling median uses a window entirely in the past relative to each t.

--- Signal 2: BTC Dominance Proxy ---

Hypothesis: when BTC is leading the market (dominance trending strongly in
either direction), the market is in a directional regime — it is being driven
by macro/BTC sentiment.  In this regime, trend-following on individual coins
should work better than when dominance is flat (choppy, rotating altcoin market).

We cannot use real BTC dominance (no market-cap data), so we use a RELATIVE
STRENGTH proxy:

Definition at timestamp t:
  1. For each symbol i, compute the N-bar (dominance_lookback) log-return:
       r_i(t) = log(close(t) / close(t-N))
  2. Equal-weight basket return:
       basket(t) = mean({r_i(t)})  excluding BTCUSDT itself
  3. BTC relative strength:
       RS(t) = r_BTC(t) - basket(t)
     (positive = BTC outperforming; negative = BTC underperforming)
  4. Rolling z-score of RS over the past dominance_zscore_window (default 40) bars:
       z(t) = (RS(t) - rolling_mean(RS)(t)) / rolling_std(RS)(t)
  5. Regime = DIRECTIONAL (allow entries) when |z(t)| >= dominance_z_threshold
     (default 0.5), else FLAT (block entries).

Rationale: |z| >= 0.5 means BTC's leadership is outside its "normal" range,
indicating a regime with directional character.  Flat z means BTC is inline
with altcoins — rotating / choppy environment.

No lookahead: all rolling statistics use windows prior to or at t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_dispersion_gate(
    prep: dict,
    gate_tf: str = "4h",
    dispersion_lookback: int = 20,
    dispersion_median_window: int = 60,
    min_symbols: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the cross-sectional dispersion regime gate.

    Parameters
    ----------
    prep:
        Symbol-keyed dict as produced by Backtester._prepare.
    gate_tf:
        Timeframe used for the dispersion computation (must be in prep[sym]["ms"]).
    dispersion_lookback:
        N — number of bars for the per-symbol return used in the cross-section.
    dispersion_median_window:
        M — rolling median window (bars) for regime classification.
    min_symbols:
        Minimum number of symbols with valid data required at each step to emit
        a non-NaN dispersion reading.  If fewer symbols have data, the step is
        treated as ALLOW (don't gate when info is insufficient).

    Returns
    -------
    grid_ms : np.ndarray (int64)
        Sorted 4h timestamps.
    allow : np.ndarray (bool)
        True = dispersion is HIGH (entries allowed), False = LOW (blocked).
    """
    # Gather (ms_array, close_array) for each symbol that has gate_tf data
    series: list[tuple[np.ndarray, np.ndarray]] = []
    grid_set: set[int] = set()
    for sym, p in prep.items():
        if gate_tf not in p["ind"] or gate_tf not in p["ms"]:
            continue
        ms = p["ms"][gate_tf]
        close = p["ind"][gate_tf]["close"].to_numpy(dtype=float)
        if len(ms) < dispersion_lookback + 2:
            continue
        series.append((ms, close))
        grid_set.update(int(x) for x in ms)

    if not series or len(series) < min_symbols:
        return np.array([], dtype=np.int64), np.array([], dtype=bool)

    grid = np.array(sorted(grid_set), dtype=np.int64)
    n = len(grid)

    # For each grid point, compute each symbol's N-bar log-return
    # ret_matrix[t_idx, sym_idx]
    ret_matrix = np.full((n, len(series)), np.nan)
    for j, (ms, close) in enumerate(series):
        for gi, t in enumerate(grid):
            # Most-recent bar index for this symbol at time t
            idx = int(np.searchsorted(ms, t, side="right") - 1)
            if idx < dispersion_lookback:
                continue
            c_now = close[idx]
            c_past = close[idx - dispersion_lookback]
            if c_past > 0 and c_now > 0:
                ret_matrix[gi, j] = np.log(c_now / c_past)

    # Cross-sectional std at each grid point (require min_symbols valid values)
    valid_counts = np.sum(~np.isnan(ret_matrix), axis=1)
    disp = np.where(
        valid_counts >= min_symbols,
        np.nanstd(ret_matrix, axis=1),
        np.nan,
    )

    # Rolling median of dispersion (strictly past window, no lookahead)
    # Use a pandas Series for convenience, then convert back
    disp_s = pd.Series(disp)
    med_disp = disp_s.rolling(window=dispersion_median_window, min_periods=max(1, dispersion_median_window // 2)).median()
    med_disp_arr = med_disp.to_numpy()

    # Allow when disp > its rolling median; NaN dispersion → allow (insufficient info)
    allow = np.ones(n, dtype=bool)
    for gi in range(n):
        d = disp[gi]
        m = med_disp_arr[gi]
        if np.isnan(d) or np.isnan(m):
            allow[gi] = True  # not enough info → don't gate
        else:
            allow[gi] = d > m

    return grid, allow


def compute_dominance_gate(
    prep: dict,
    gate_tf: str = "4h",
    dominance_lookback: int = 20,
    dominance_zscore_window: int = 40,
    dominance_z_threshold: float = 0.5,
    btc_symbol: str = "BTCUSDT",
    min_alts: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the BTC-dominance proxy regime gate.

    Parameters
    ----------
    prep:
        Symbol-keyed dict as produced by Backtester._prepare.
    gate_tf:
        Timeframe (must be in prep[sym]["ms"]).
    dominance_lookback:
        N — bars for per-symbol log-return.
    dominance_zscore_window:
        Rolling window (bars) for the z-score of BTC relative strength.
    dominance_z_threshold:
        |z| threshold above which we call the regime DIRECTIONAL (allow entries).
    btc_symbol:
        The BTC ticker in prep.
    min_alts:
        Minimum number of non-BTC symbols needed to compute basket.

    Returns
    -------
    grid_ms : np.ndarray (int64)
        Sorted 4h timestamps.
    allow : np.ndarray (bool)
        True = BTC dominance is DIRECTIONAL (entries allowed).
    """
    # Gather series
    sym_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    grid_set: set[int] = set()
    for sym, p in prep.items():
        if gate_tf not in p["ind"] or gate_tf not in p["ms"]:
            continue
        ms = p["ms"][gate_tf]
        close = p["ind"][gate_tf]["close"].to_numpy(dtype=float)
        if len(ms) < dominance_lookback + 2:
            continue
        sym_series[sym] = (ms, close)
        grid_set.update(int(x) for x in ms)

    if btc_symbol not in sym_series:
        # No BTC data → can't compute dominance → don't gate
        return np.array([], dtype=np.int64), np.array([], dtype=bool)

    alt_syms = [s for s in sym_series if s != btc_symbol]
    if len(alt_syms) < min_alts:
        return np.array([], dtype=np.int64), np.array([], dtype=bool)

    grid = np.array(sorted(grid_set), dtype=np.int64)
    n = len(grid)

    btc_ms, btc_close = sym_series[btc_symbol]

    # Compute RS at each grid point
    rs = np.full(n, np.nan)
    for gi, t in enumerate(grid):
        # BTC return
        btc_idx = int(np.searchsorted(btc_ms, t, side="right") - 1)
        if btc_idx < dominance_lookback:
            continue
        c_btc_now = btc_close[btc_idx]
        c_btc_past = btc_close[btc_idx - dominance_lookback]
        if c_btc_now <= 0 or c_btc_past <= 0:
            continue
        r_btc = np.log(c_btc_now / c_btc_past)

        # Alt basket return
        alt_returns = []
        for alt_sym in alt_syms:
            alt_ms, alt_close = sym_series[alt_sym]
            alt_idx = int(np.searchsorted(alt_ms, t, side="right") - 1)
            if alt_idx < dominance_lookback:
                continue
            c_now = alt_close[alt_idx]
            c_past = alt_close[alt_idx - dominance_lookback]
            if c_now > 0 and c_past > 0:
                alt_returns.append(np.log(c_now / c_past))

        if len(alt_returns) < min_alts:
            continue
        basket = np.mean(alt_returns)
        rs[gi] = r_btc - basket

    # Rolling z-score of RS (strictly causal: mean/std from past window)
    rs_s = pd.Series(rs)
    roll_mean = rs_s.rolling(window=dominance_zscore_window, min_periods=max(1, dominance_zscore_window // 2)).mean()
    roll_std = rs_s.rolling(window=dominance_zscore_window, min_periods=max(1, dominance_zscore_window // 2)).std()

    roll_mean_arr = roll_mean.to_numpy()
    roll_std_arr = roll_std.to_numpy()

    allow = np.ones(n, dtype=bool)
    for gi in range(n):
        r = rs[gi]
        mu = roll_mean_arr[gi]
        sigma = roll_std_arr[gi]
        if np.isnan(r) or np.isnan(mu) or np.isnan(sigma) or sigma < 1e-10:
            allow[gi] = True  # not enough info → don't gate
        else:
            z = (r - mu) / sigma
            allow[gi] = abs(z) >= dominance_z_threshold

    return grid, allow
