"""Cross-sectional (relative-strength) momentum backtester — market-neutral.

Each rebalance, rank all symbols by momentum and hold a dollar-neutral book:
long the top-k, short the bottom-k, equal weight. Being market-neutral sheds
the BTC-beta chop that breaks directional strategies.

Correctness is everything here (a lookahead or accounting slip flips the result):
- NO LOOKAHEAD: the ranking at rebalance bar i uses prices only up to bar i. The
  position is held i -> i+rebalance_bars and earns that FORWARD return (the bet's
  realised outcome, not lookahead).
- Dollar-neutral: long leg weights sum to +0.5, short leg to -0.5 (gross 1.0).
- Fees are TURNOVER-based: cost = (taker_fee+slippage) * sum|w_new - w_old| each
  rebalance, so a stable ranking is cheap and a churning one is correctly punished.

Returns are measured PER REBALANCE PERIOD; PF/expectancy/Sharpe are computed on
that series, net of fees.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

log = get_logger("cross_sectional")

_BARS_PER_YEAR_4H = 6 * 365   # 4h bars in a year, for Sharpe annualisation base


@dataclass
class XSConfig:
    lookback_bars: int        # momentum lookback in base-tf bars
    k: int                    # long top-k, short bottom-k
    rebalance_bars: int       # rebalance every N base-tf bars
    risk_adjust: bool = False # rank by return / ATR% instead of raw return
    vol_lookback: int = 30    # bars for ATR% if risk_adjust
    invert: bool = False      # True = mean-reversion (long losers, short winners)
    buffer: int = 0           # hysteresis: hold until rank exits top/bottom-(k+buffer)
    weight_mode: str = "equal"  # "equal" or "inv_atr" (vol-targeted)
    vol_target: float | None = None  # annualized vol target (None=off); scales gross exposure
    max_leverage: float = 1.0   # cap on gross-exposure scaling from vol-targeting
    pos_cap: float | None = None  # max |weight| per position (None=off)
    vol_est_window: int = 10    # periods of past returns for realized-vol estimate
    confirm_lookback: int | None = None  # momentum-quality: require sign agreement across lookbacks


@dataclass
class XSResult:
    period_returns: np.ndarray = field(default_factory=lambda: np.array([]))
    period_times: np.ndarray = field(default_factory=lambda: np.array([]))
    equity_curve: list[float] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


class CrossSectionalBacktester:
    def __init__(self, taker_fee: float = 0.0004, slippage: float = 0.0005,
                 base_tf: str = "4h", cost_mode: str = "taker", maker_fee: float = 0.0002):
        # One-way cost charged per unit of turnover. Taker: fee+slippage (round-trip
        # ~0.18%). Maker: post-only limit fee only, no slippage (~0.04% round-trip) —
        # assumes the limit order fills (fill-risk caveat; not modeled).
        self.cost = maker_fee if cost_mode == "maker" else (taker_fee + slippage)
        self.cost_mode = cost_mode
        self.base_tf = base_tf

    # ------------------------------------------------------------------ #
    def run(self, close_panel: pd.DataFrame, atr_panel: pd.DataFrame | None,
            cfg: XSConfig, start_idx: int | None = None,
            end_idx: int | None = None,
            funding_panel: pd.DataFrame | None = None,
            regime_scale: np.ndarray | None = None) -> XSResult:
        """`close_panel`: index = base-tf timestamps, columns = symbols, values =
        close (aligned). `atr_panel`: same shape ATR (for risk_adjust / inv_atr).
        `funding_panel`: same shape, funding rate settled per bar per symbol (for
        the perp-carry P&L on held legs). start/end_idx bound the rebalance range."""
        prices = close_panel.to_numpy(dtype=float)
        n_bars, n_sym = prices.shape
        times = close_panel.index.to_numpy()
        atr = atr_panel.to_numpy(dtype=float) if atr_panel is not None else None
        fund = (funding_panel.reindex(columns=close_panel.columns).to_numpy(dtype=float)
                if funding_panel is not None else None)
        ppy = _BARS_PER_YEAR_4H / cfg.rebalance_bars   # periods/year, for vol-target

        lo = max(cfg.lookback_bars, cfg.vol_lookback if cfg.risk_adjust else 0,
                 cfg.confirm_lookback or 0)
        first = max(lo, start_idx if start_idx is not None else 0)
        last = (end_idx if end_idx is not None else n_bars - 1)
        if 2 * cfg.k > n_sym:
            log.warning("Need >= %d symbols for k=%d; have %d", 2 * cfg.k, cfg.k, n_sym)
            return XSResult(metrics={"n_periods": 0})

        prev_w = np.zeros(n_sym)
        cur_long: list[int] = []     # currently-held longs (for buffer hysteresis)
        cur_short: list[int] = []
        rets, raw_rets, ptimes = [], [], []   # raw_rets = unlevered (for vol-target sizing)

        def _pick(cur, fill_order, buf_set):
            """Keep held names still inside the buffer set; fill to k from fill_order
            (best-first). buffer=0 -> reduces to plain top/bottom-k."""
            out = [s for s in cur if s in buf_set]
            for s in fill_order:
                if len(out) >= cfg.k:
                    break
                if s not in out:
                    out.append(s)
            return out[:cfg.k]

        i = first
        while i + cfg.rebalance_bars <= last:
            mom = prices[i] / prices[i - cfg.lookback_bars] - 1.0   # momentum at bar i (<= i only)
            score = mom.copy()
            if cfg.risk_adjust:
                # ATR% as the risk scaler; guard zeros/NaN
                ap = (atr[i] / prices[i]) if atr is not None else np.ones(n_sym)
                score = mom / np.where(ap > 1e-9, ap, np.nan)

            valid = np.isfinite(score) & np.isfinite(prices[i]) & np.isfinite(prices[i + cfg.rebalance_bars])
            # Momentum-quality (filter 3): require the sign of a second-lookback
            # momentum to AGREE — drops weak/whipsaw legs where horizons disagree.
            if cfg.confirm_lookback is not None:
                mom2 = prices[i] / prices[i - cfg.confirm_lookback] - 1.0
                valid = valid & np.isfinite(mom2) & (np.sign(mom) == np.sign(mom2))
            if valid.sum() < 2 * cfg.k:
                i += cfg.rebalance_bars
                continue

            # Sort VALID symbols only, ascending by score.
            valid_idx = np.where(valid)[0]
            order = valid_idx[np.argsort(score[valid_idx])]
            kb = cfg.k + cfg.buffer
            high_fill = list(order[-cfg.k:][::-1])         # strongest first
            low_fill = list(order[:cfg.k])                 # weakest first
            high_buf = set(order[-kb:].tolist())
            low_buf = set(order[:kb].tolist())
            # momentum: long winners / short losers; invert => mean-reversion.
            if cfg.invert:
                long_fill, long_buf, short_fill, short_buf = low_fill, low_buf, high_fill, high_buf
            else:
                long_fill, long_buf, short_fill, short_buf = high_fill, high_buf, low_fill, low_buf
            new_long = _pick(cur_long, long_fill, long_buf)
            new_short = _pick(cur_short, short_fill, short_buf)
            cur_long, cur_short = new_long, new_short

            target_w = np.zeros(n_sym)
            if cfg.weight_mode == "inv_atr" and atr is not None:
                apct = atr[i] / prices[i]

                def _w(idxs, total):
                    inv = np.array([1.0 / apct[j] if np.isfinite(apct[j]) and apct[j] > 1e-9
                                    else 0.0 for j in idxs])
                    inv = inv if inv.sum() > 0 else np.ones(len(idxs))
                    return total * inv / inv.sum()
                for j, w in zip(new_long, _w(new_long, 0.5)):
                    target_w[j] = w
                for j, w in zip(new_short, _w(new_short, 0.5)):
                    target_w[j] = -w
            else:
                for j in new_long:
                    target_w[j] = 0.5 / cfg.k
                for j in new_short:
                    target_w[j] = -0.5 / cfg.k

            # Per-position cap (optional): clip then leave (slightly reduces gross).
            if cfg.pos_cap is not None:
                target_w = np.clip(target_w, -cfg.pos_cap, cfg.pos_cap)

            # Vol-targeting (optional, CAUSAL): scale gross by target/realized using
            # only PAST unlevered returns; de-levers when realized vol spikes.
            scale = min(1.0, cfg.max_leverage)
            if cfg.vol_target is not None and len(raw_rets) >= cfg.vol_est_window:
                rv = float(np.std(raw_rets[-cfg.vol_est_window:]))
                if rv > 1e-9:
                    scale = min(cfg.vol_target / np.sqrt(ppy) / rv, cfg.max_leverage)
                    scale = max(scale, 0.0)
            # Regime filter (filters 1/2/4): a causal per-bar exposure multiplier in
            # [0,1] (sit out / scale down in choppy regimes). Precomputed no-lookahead.
            rs = float(regime_scale[i]) if regime_scale is not None else 1.0
            eff = scale * rs
            scaled_w = target_w * eff

            turnover = np.abs(scaled_w - prev_w).sum()
            fee = self.cost * turnover

            fwd = prices[i + cfg.rebalance_bars] / prices[i] - 1.0
            fwd = np.where(np.isfinite(fwd), fwd, 0.0)
            raw_gross = np.nansum(target_w * fwd)            # unlevered (gross 1.0)
            # Funding P&L over the holding period: long pays positive funding, short
            # receives it -> pnl = -sum(w * period_funding).
            raw_fund = 0.0
            if fund is not None:
                period_fund = np.nansum(fund[i + 1:i + cfg.rebalance_bars + 1], axis=0)
                raw_fund = -np.nansum(target_w * period_fund)
            net = eff * (raw_gross + raw_fund) - fee
            rets.append(net)
            raw_rets.append(rs * (raw_gross + raw_fund))     # regime-filtered, for vol sizing
            ptimes.append(times[i])
            prev_w = scaled_w
            i += cfg.rebalance_bars

        # close final book (exit turnover)
        if len(rets) and prev_w.any():
            rets[-1] -= self.cost * np.abs(prev_w).sum()

        return self._finalize(np.array(rets), np.array(ptimes), cfg)

    # ------------------------------------------------------------------ #
    def _finalize(self, rets: np.ndarray, ptimes: np.ndarray, cfg: XSConfig) -> XSResult:
        res = XSResult(period_returns=rets, period_times=ptimes)
        if len(rets) == 0:
            res.metrics = {"n_periods": 0, "pf": 0.0, "expectancy": 0.0,
                           "total_return": 0.0, "max_drawdown": 0.0, "sharpe": 0.0,
                           "win_rate": 0.0}
            return res
        equity = 1.0
        curve = [1.0]
        peak, max_dd = 1.0, 0.0
        for r in rets:
            equity *= (1 + r)
            curve.append(equity)
            peak = max(peak, equity)
            max_dd = max(max_dd, (peak - equity) / peak if peak > 0 else 0.0)
        wins = rets[rets > 0].sum()
        losses = -rets[rets < 0].sum()
        periods_per_year = _BARS_PER_YEAR_4H / cfg.rebalance_bars
        res.equity_curve = curve
        res.metrics = {
            "n_periods": len(rets),
            "pf": float(wins / losses) if losses > 0 else float("inf"),
            "expectancy": float(rets.mean()),
            "win_rate": float((rets > 0).mean()),
            "total_return": float(equity - 1.0),
            "max_drawdown": float(max_dd),
            "sharpe": float(rets.mean() / rets.std() * np.sqrt(periods_per_year))
            if rets.std() > 0 else 0.0,
        }
        return res


# ---------------------------------------------------------------------- #
def build_panels(data: dict[str, dict[str, pd.DataFrame]], base_tf: str = "4h"
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aligned close + ATR panels (index = base-tf close_time, cols = symbols).

    ATR is computed simply (Wilder-ish via rolling true range) so the panel is
    self-contained; only used when a config is risk-adjusted.
    """
    closes, atrs = {}, {}
    for sym, frames in data.items():
        df = frames[base_tf]
        s = df.set_index("close_time")
        closes[sym] = s["close"]
        tr = pd.concat([
            s["high"] - s["low"],
            (s["high"] - s["close"].shift()).abs(),
            (s["low"] - s["close"].shift()).abs(),
        ], axis=1).max(axis=1)
        atrs[sym] = tr.rolling(14).mean()
    # Union of timestamps; keep symbols with varied listing dates (NaN where absent).
    # The backtester's per-period valid-mask excludes symbols lacking finite momentum,
    # so the tradeable universe grows over time as symbols list — this is what enables
    # breadth without collapsing the window to the latest-listed symbol's start.
    close_panel = pd.DataFrame(closes).dropna(how="all").sort_index()
    atr_panel = pd.DataFrame(atrs).reindex(close_panel.index)
    return close_panel, atr_panel


def build_funding_panel(funding_data: dict[str, pd.DataFrame],
                        close_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Funding rate settled in each 4h bar, per symbol, aligned to close_index.

    Each 8h funding settlement is assigned to the first bar with close_time >= its
    fundingTime (the bar over which a holder incurs it). Bars with no settlement = 0.
    """
    idx_ms = (close_index.astype("int64") // 1_000_000).to_numpy()
    cols = {}
    for sym, fdf in funding_data.items():
        arr = np.zeros(len(close_index))
        if fdf is not None and len(fdf):
            ft = fdf["fundingTime"].to_numpy(dtype="int64")
            rate = fdf["fundingRate"].to_numpy(dtype=float)
            bars = np.searchsorted(idx_ms, ft, side="left")
            for b, r in zip(bars, rate):
                if 0 <= b < len(arr):
                    arr[b] += r
        cols[sym] = arr
    return pd.DataFrame(cols, index=close_index)
