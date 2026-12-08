"""Order-flow / CVD feature panel built from Binance taker volume data.

All features are computed per-bar using only that bar and past bars — no
lookahead.  Intended for use as a signal panel aligned with OI panels and
forward returns via the ``close_time`` index.

Data contract
-------------
Input DataFrames must carry at minimum:
    close_time       : datetime64[ns, UTC] — bar close timestamp
    volume           : float — total base-asset volume traded in the bar
    taker_buy_base   : float — subset bought by aggressive takers (market-buy)
    taker_sell_base  : implicitly (volume - taker_buy_base)
"""
from __future__ import annotations

import pandas as pd

from src.utils.logger import get_logger

log = get_logger("ml.order_flow")

# ---------------------------------------------------------------------------
# Per-bar primitives
# ---------------------------------------------------------------------------

def taker_delta(df: pd.DataFrame) -> pd.Series:
    """Per-bar taker buy/sell imbalance, bounded in [-1, 1].

    Formula: (2 * taker_buy_base - volume) / volume

    Returns +1 when all volume is aggressive-buy, -1 when all is
    aggressive-sell, and 0 when perfectly balanced.  Bars with zero volume
    receive 0.0 to avoid division by zero.
    """
    vol = df["volume"]
    buy = df["taker_buy_base"]
    safe_vol = vol.where(vol > 0, other=1.0)          # guard div-by-zero
    delta = (2.0 * buy - vol) / safe_vol
    delta = delta.where(vol > 0, other=0.0)            # zero-vol bars → 0
    return delta.clip(-1.0, 1.0).rename("taker_delta")


def cvd(df: pd.DataFrame) -> pd.Series:
    """Cumulative volume delta: running net taker flow (base-asset units).

    cvd[t] = Σ_{i=0}^{t} (taker_buy_base[i] - taker_sell_base[i])
           = Σ (2 * taker_buy_base[i] - volume[i])

    The CVD resets to the beginning of the supplied DataFrame; pass the full
    history to keep a continuous running total.
    """
    net = 2.0 * df["taker_buy_base"] - df["volume"]
    return net.cumsum().rename("cvd")


def cvd_change(df: pd.DataFrame, n: int) -> pd.Series:
    """n-bar change in CVD, normalised by the rolling sum of volume over n.

    Formula:  (cvd[t] - cvd[t-n]) / rolling_volume_sum[t]

    Normalising by rolling volume makes the value scale-free and comparable
    across symbols and time.  Bars where the rolling volume is zero receive
    0.0.

    Parameters
    ----------
    df : DataFrame with ``volume`` and ``taker_buy_base`` columns.
    n  : Look-back window in bars.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    _cvd = cvd(df)
    delta_cvd = _cvd - _cvd.shift(n)

    roll_vol = df["volume"].rolling(n, min_periods=1).sum()
    safe_vol = roll_vol.where(roll_vol > 0, other=1.0)
    result = delta_cvd / safe_vol
    result = result.where(roll_vol > 0, other=0.0)
    return result.rename(f"cvd_change_{n}")


def taker_delta_smooth(df: pd.DataFrame, n: int = 3) -> pd.Series:
    """Rolling mean of taker_delta over the last n bars (centred=False).

    Uses ``min_periods=1`` so the first few bars return a partial mean
    rather than NaN.
    """
    td = taker_delta(df)
    return td.rolling(n, min_periods=1).mean().rename(f"taker_delta_smooth{n}")


# ---------------------------------------------------------------------------
# Panel builder
# ---------------------------------------------------------------------------

def build_order_flow_panel(
    data: dict[str, dict[str, pd.DataFrame]],
    base_tf: str = "4h",
) -> dict[str, pd.DataFrame]:
    """Assemble a per-symbol order-flow panel indexed by ``close_time``.

    Parameters
    ----------
    data    : Mapping of symbol → {timeframe → DataFrame}.
              Each DataFrame must contain the columns documented at the top
              of this module.
    base_tf : Key to look up inside each symbol's dict (default ``"4h"``).

    Returns
    -------
    Mapping of symbol → DataFrame with columns:

    ==============================  ==========================================
    taker_delta                     Bounded [-1, 1] buy/sell imbalance
    taker_delta_smooth3             3-bar rolling mean of taker_delta
    cvd                             Cumulative volume delta (running)
    cvd_change_1                    1-bar CVD change normalised by volume
    cvd_change_6                    6-bar CVD change normalised by volume (≈24 h)
    ==============================  ==========================================

    The DataFrame is indexed by ``close_time`` (tz-aware UTC) so it aligns
    with OI panels and forward-return series via timestamp joins.
    """
    panels: dict[str, pd.DataFrame] = {}

    for symbol, tfs in data.items():
        df = tfs.get(base_tf)
        if df is None:
            log.warning("Symbol %s: no '%s' timeframe — skipping", symbol, base_tf)
            continue

        required = {"close_time", "volume", "taker_buy_base"}
        missing = required - set(df.columns)
        if missing:
            log.error("Symbol %s: missing columns %s — skipping", symbol, missing)
            continue

        # Work on a clean copy; reset to integer index for rolling ops
        wdf = df.reset_index(drop=True)

        panel = pd.DataFrame(index=wdf["close_time"])
        panel.index.name = "close_time"

        panel["taker_delta"]        = taker_delta(wdf).values
        panel["taker_delta_smooth3"] = taker_delta_smooth(wdf, n=3).values
        panel["cvd"]                = cvd(wdf).values
        panel["cvd_change_1"]       = cvd_change(wdf, n=1).values
        panel["cvd_change_6"]       = cvd_change(wdf, n=6).values

        panels[symbol] = panel
        log.debug("Built order-flow panel for %s: %d rows", symbol, len(panel))

    return panels
