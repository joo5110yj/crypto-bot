"""Portfolio backtester for the regime-adaptive strategy.

Shared-clock simulation: all symbols advance on one timeline against one equity
balance, with the REAL risk layer in the loop — PositionSizer (fixed-risk +
liquidation-buffer rejection) sizes every entry and RiskManager (daily/weekly
breakers, correlation guard, max positions, notional cap) gates it. PnL is
tracked in quote (USDT); fees, slippage, and 8h funding are charged in quote.

Accounting per trade is reported both in quote PnL and R-multiple
(pnl / dollar-risk). Liquidation is detected via intrabar gap risk: a bar that
opens beyond the stop AND beyond the isolated liquidation price.

Set use_risk_layer=False to measure the raw strategy without portfolio guards.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.analysis import indicators, signal_generator
from src.analysis.contracts import IndicatorSnapshot
from src.analysis.regime import detect_regime
from src.models import Direction, TradeSignal
from src.risk.position_sizer import PositionSizer, liquidation_price
from src.risk.risk_manager import RiskManager
from src.utils.logger import get_logger

log = get_logger("backtester")


@dataclass
class Trade:
    symbol: str
    direction: Direction
    regime: str
    entry_time: int
    entry: float
    exit_time: int
    exit: float
    qty: float
    pnl: float                 # quote (USDT), net of fees + funding
    r_multiple: float          # pnl / dollar-risk
    exit_reason: str
    liquidated: bool = False


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def report(self) -> str:
        m = self.metrics
        lines = [
            "=" * 52,
            "  BACKTEST RESULT",
            "=" * 52,
            f"  Trades:           {m.get('n_trades', 0)}",
            f"  Win rate:         {m.get('win_rate', 0):.1%}",
            f"  Avg win / loss:   {m.get('avg_win_r', 0):+.2f}R / {m.get('avg_loss_r', 0):+.2f}R",
            f"  Expectancy:       {m.get('expectancy_r', 0):+.3f}R / trade",
            f"  Profit factor:    {m.get('profit_factor', 0):.2f}",
            f"  Sharpe-like:      {m.get('sharpe', 0):.2f}",
            f"  Total return:     {m.get('total_return', 0):+.1%}",
            f"  Max drawdown:     {m.get('max_drawdown', 0):.1%}",
            f"  Liquidations:     {m.get('liquidations', 0)}",
            f"  Final equity:     {m.get('final_equity', 0):,.2f}",
            "=" * 52,
        ]
        return "\n".join(lines)


def _ms_array(df: pd.DataFrame) -> np.ndarray:
    return (df["close_time"].astype("int64") // 1_000_000).to_numpy()


def _dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


# backwards-compatible alias used by tests
_liq_price = liquidation_price


class Backtester:
    def __init__(self, cfg: dict, tiers: dict[str, int] | None = None,
                 majors: list[str] | None = None, starting_equity: float = 10_000.0,
                 base_tf: str = "1h", use_risk_layer: bool = True, signal_fn=None,
                 precomputed_ind: dict | None = None):
        self.cfg = cfg
        self.tiers = tiers or {}
        self.majors = majors or ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
        self.starting_equity = starting_equity
        self.base_tf = base_tf
        self.use_risk_layer = use_risk_layer
        # Pluggable strategy: signal_fn(symbol, snaps, regime_state, funding_rate,
        # oi_bias, cfg, tier) -> TradeSignal | None. Defaults to the trend pipeline.
        self.signal_fn = signal_fn or signal_generator.generate_signal
        # Optional {symbol: {tf: indicator_frame}} to skip recompute across runs
        # (indicator frames depend only on price data, not strategy cfg).
        self.precomputed_ind = precomputed_ind
        self.taker_fee = float(cfg.get("taker_fee", 0.0004))
        self.slippage = float(cfg.get("slippage_pct", 0.0005))
        self.leverage = float(cfg.get("max_leverage", 10))
        self.risk_frac = float(cfg.get("risk_percent", 1.0)) / 100.0
        self.funding_hours = float(cfg.get("funding_interval_hours", 8))
        self.atr_trail = float(cfg.get("atr_trail_multiplier", 1.5))
        self.atr_stop_mult = float(cfg.get("atr_stop_multiplier", 1.5))
        self.partial_at_r = float(cfg.get("partial_exit_at_r", 2.0))
        self.partial_ratio = float(cfg.get("partial_exit_ratio", 0.30))
        self.breakeven_r = float(cfg.get("breakeven_at_r", 1.0))
        self.max_hold_hours = float(cfg.get("max_hold_hours", 48))
        self.max_positions = int(cfg.get("max_positions", 8))
        # Market-wide regime filter (gates NEW entries; open positions still managed).
        self.market_adx_filter = bool(cfg.get("market_adx_filter", False))
        self.market_atr_filter = bool(cfg.get("market_atr_filter", False))
        self.market_adx_threshold = float(cfg.get("market_adx_threshold", 25))
        self.market_atr_lookback = int(cfg.get("market_atr_lookback", 20))
        self.market_min_frac = float(cfg.get("market_min_frac", 0.5))
        self._gate_ms = None
        self._gate_allow = None

    # ------------------------------------------------------------------ #
    def run(self, data: dict[str, dict[str, pd.DataFrame]],
            funding: dict[str, pd.DataFrame] | None = None) -> BacktestResult:
        prep = self._prepare(data, funding)
        if not prep:
            return self._aggregate([], [self.starting_equity])

        if self.market_adx_filter or self.market_atr_filter:
            self._gate_ms, self._gate_allow = self._compute_market_gate(prep)

        # Global event timeline: (t, symbol, base_index) past warmup, time-ordered.
        events: list[tuple[int, str, int]] = []
        for symbol, p in prep.items():
            for i in range(indicators.MIN_ROWS, len(p["base"])):
                events.append((int(p["base_ms"][i]), symbol, i))
        events.sort(key=lambda e: e[0])

        equity = self.starting_equity
        risk = RiskManager(self.cfg, majors=self.majors, db_path=":memory:",
                           starting_equity=equity)
        sizer = PositionSizer(self.cfg)
        open_pos: dict[str, dict] = {}
        trades: list[Trade] = []
        curve = [equity]

        for t, symbol, i in events:
            p = prep[symbol]
            bar = p["base"].iloc[i]
            o, h, l, c = (float(bar["open"]), float(bar["high"]),
                          float(bar["low"]), float(bar["close"]))

            if symbol in open_pos:
                closed = self._manage(open_pos[symbol], symbol, t, o, h, l, c,
                                      p["fr_times"], p["fr_rates"])
                if closed is not None:
                    equity += closed.pnl
                    trades.append(closed)
                    del open_pos[symbol]
                    curve.append(equity)
                    if self.use_risk_layer:
                        risk.update_equity(equity, now=_dt(t))
                continue

            # Market-wide regime gate: skip NEW entries when the market is choppy.
            if (self._gate_allow is not None) and not self._market_allowed(t):
                continue

            snaps = self._snapshots_at(p["ind"], p["ms"], t)
            if snaps is None:
                continue
            sig = self._signal(symbol, snaps, p["tier"], p["fr_times"], p["fr_rates"], t)
            if sig is None:
                continue
            pos = self._try_open(sig, t, equity, risk, sizer, open_pos)
            if pos is not None:
                open_pos[symbol] = pos

        # Close any still-open positions at their last bar.
        for symbol, pos in open_pos.items():
            last = prep[symbol]["base"].iloc[-1]
            tr = self._realize(pos, float(last["close"]), int(prep[symbol]["base_ms"][-1]),
                               "end_of_data")
            equity += tr.pnl
            trades.append(tr)
            curve.append(equity)

        trades.sort(key=lambda tr: tr.exit_time)
        return self._aggregate(trades, curve)

    # ------------------------------------------------------------------ #
    def _prepare(self, data, funding):
        prep = {}
        for symbol, frames in data.items():
            if self.base_tf not in frames or len(frames[self.base_tf]) < indicators.MIN_ROWS + 5:
                log.warning("backtest: %s missing/short base tf, skipping", symbol)
                continue
            base = frames[self.base_tf].reset_index(drop=True)
            pre = self.precomputed_ind.get(symbol) if self.precomputed_ind else None
            ind = pre or {tf: indicators.indicator_frame(df) for tf, df in frames.items()}
            ms = {tf: _ms_array(df) for tf, df in frames.items()}
            fr_times = fr_rates = None
            if funding and symbol in funding and not funding[symbol].empty:
                fdf = funding[symbol].sort_values("fundingTime")
                fr_times = fdf["fundingTime"].to_numpy()
                fr_rates = fdf["fundingRate"].astype(float).to_numpy()
            prep[symbol] = {"base": base, "ind": ind, "ms": ms,
                            "base_ms": ms[self.base_tf], "fr_times": fr_times,
                            "fr_rates": fr_rates, "tier": self.tiers.get(symbol, 1)}
        return prep

    # ------------------------------------------------------------------ #
    def _compute_market_gate(self, prep) -> tuple[np.ndarray, np.ndarray]:
        """Build a market-wide entry gate on the 4h grid (no lookahead).

        At each 4h timestamp, compute the fraction of symbols that are (a)
        trending (4h ADX > threshold) and/or (b) in expanding volatility (ATR
        above its rolling mean). Entries are allowed only when the enabled
        filter(s) clear `market_min_frac`. Combined = both must clear.
        """
        gate_tf = "4h"
        per = {}
        grid_set: set[int] = set()
        for sym, p in prep.items():
            if gate_tf not in p["ind"]:
                continue
            f = p["ind"][gate_tf]
            ms = p["ms"][gate_tf]
            adx = f["adx"].to_numpy()
            atr = f["atr"]
            atr_exp = (atr > atr.rolling(self.market_atr_lookback).mean()).to_numpy()
            per[sym] = (ms, adx, atr_exp)
            grid_set.update(int(x) for x in ms)
        if not per:
            return np.array([]), np.array([], dtype=bool)

        grid = np.array(sorted(grid_set))
        valid = np.zeros(len(grid))
        adx_true = np.zeros(len(grid))
        atr_true = np.zeros(len(grid))
        for ms, adx, atr_exp in per.values():
            idx = np.searchsorted(ms, grid, side="right") - 1
            ok = idx >= 0
            ci = np.clip(idx, 0, len(adx) - 1)
            a = adx[ci]
            a_ok = ok & ~np.isnan(a)
            valid += a_ok
            adx_true += np.where(a_ok, a > self.market_adx_threshold, 0)
            atr_true += np.where(ok, atr_exp[ci], 0)
        frac_adx = np.divide(adx_true, valid, out=np.zeros_like(adx_true), where=valid > 0)
        frac_atr = np.divide(atr_true, valid, out=np.zeros_like(atr_true), where=valid > 0)

        allow = np.ones(len(grid), dtype=bool)
        if self.market_adx_filter:
            allow &= frac_adx >= self.market_min_frac
        if self.market_atr_filter:
            allow &= frac_atr >= self.market_min_frac
        return grid, allow

    def _market_allowed(self, t: int) -> bool:
        i = int(np.searchsorted(self._gate_ms, t, side="right") - 1)
        return bool(self._gate_allow[i]) if i >= 0 else True

    def _snapshots_at(self, ind, ms, t) -> dict[str, IndicatorSnapshot] | None:
        out = {}
        for tf, frame in ind.items():
            idx = int(np.searchsorted(ms[tf], t, side="right") - 1)
            if idx < 0:
                return None
            snap = indicators.snapshot_from_row(frame.iloc[idx], t)
            if snap is None:
                return None
            out[tf] = snap
        return out

    def _signal(self, symbol, snaps, tier, fr_times, fr_rates, t) -> TradeSignal | None:
        fr = self._funding_rate_at(fr_times, fr_rates, t)
        regime_state = detect_regime(snaps, self.cfg, funding_rate=fr)
        return self.signal_fn(
            symbol, snaps, regime_state, funding_rate=fr, oi_bias=None,
            cfg=self.cfg, tier=tier)

    # ------------------------------------------------------------------ #
    def _try_open(self, sig, t, equity, risk, sizer, open_pos) -> dict | None:
        """Apply the risk layer (sizing + gates) and open if approved."""
        if self.use_risk_layer:
            eff_equity = equity * risk.size_multiplier()
            sizing = sizer.size(sig, eff_equity, leverage=self.leverage,
                                symbol_filters={}, tier=sig.tier)
            if not sizing.approved:
                log.debug("rejected %s: %s", sig.symbol, sizing.reason)
                return None
            open_list = [{"symbol": s, "direction": p["direction"], "notional": p["notional"]}
                         for s, p in open_pos.items()]
            ok, reason = risk.can_trade(sig, open_list, sizing.notional)
            if not ok:
                log.debug("risk blocked %s: %s", sig.symbol, reason)
                return None
            return self._open(sig, t, qty=sizing.qty)
        # raw mode: nominal fixed-risk qty, no portfolio gates
        if len(open_pos) >= self.max_positions or sig.symbol in open_pos:
            return None
        risk_amount = equity * self.risk_frac
        qty = risk_amount / max(sig.risk_per_unit, 1e-9)
        return self._open(sig, t, qty=qty)

    def _open(self, sig: TradeSignal, t: int, qty: float | None = None) -> dict:
        slip = self.slippage * sig.entry
        entry = sig.entry + slip * sig.direction.sign          # adverse fill
        risk = max(abs(entry - sig.stop), 1e-9)
        if qty is None:                                         # unit-test convenience
            qty = 1.0
        return {
            "symbol": sig.symbol, "direction": sig.direction,
            "regime": sig.regime.value if sig.regime else "?",
            "entry": entry, "stop": sig.stop, "tp": sig.tp, "trailing": sig.trailing_flag,
            "risk": risk, "atr": risk / self.atr_stop_mult, "qty": qty,
            "notional": qty * entry, "entry_time": t, "last_funding_t": t,
            "best": entry, "breakeven_done": False, "partial_done": False,
            "liq": liquidation_price(sig.direction, entry, self.leverage),
            "funding_quote": 0.0, "partial_pnl": 0.0,
        }

    def _manage(self, pos, symbol, t, open_, high, low, close,
                fr_times, fr_rates) -> Trade | None:
        """One base bar for an open position. Causal ordering (no intrabar
        lookahead): test the RESTING stop/tp first, then ratchet for next bar."""
        d = pos["direction"]
        sign = d.sign
        self._accrue_funding(pos, t, fr_times, fr_rates)

        if (t - pos["entry_time"]) / 3_600_000 >= self.max_hold_hours:
            return self._realize(pos, close, t, "max_hold")

        stop = pos["stop"]
        gapped = (d is Direction.LONG and open_ <= stop) or (d is Direction.SHORT and open_ >= stop)
        if gapped:
            liquidated = (d is Direction.LONG and open_ <= pos["liq"]) or \
                         (d is Direction.SHORT and open_ >= pos["liq"])
            return self._realize(pos, open_, t, "gap_stop", liquidated=liquidated)
        if (d is Direction.LONG and low <= stop) or (d is Direction.SHORT and high >= stop):
            return self._realize(pos, stop, t, "stop")
        if pos["tp"] is not None:
            if (d is Direction.LONG and high >= pos["tp"]) or (d is Direction.SHORT and low <= pos["tp"]):
                return self._realize(pos, pos["tp"], t, "tp")

        # ratchet for next bar
        fav = high if d is Direction.LONG else low
        pos["best"] = max(pos["best"], fav) if d is Direction.LONG else min(pos["best"], fav)
        r_extreme = (pos["best"] - pos["entry"]) * sign / pos["risk"]
        if not pos["partial_done"] and r_extreme >= self.partial_at_r:
            self._take_partial(pos)
        if not pos["breakeven_done"] and r_extreme >= self.breakeven_r:
            pos["stop"] = pos["entry"]
            pos["breakeven_done"] = True
        if pos["trailing"]:
            trail = pos["best"] - sign * self.atr_trail * pos["atr"]
            pos["stop"] = max(pos["stop"], trail) if d is Direction.LONG else min(pos["stop"], trail)
        return None

    def _take_partial(self, pos) -> None:
        """Scale out partial_ratio of the position at +partial_at_r (in quote)."""
        d = pos["direction"]
        price = pos["entry"] + d.sign * self.partial_at_r * pos["risk"]
        slice_qty = self.partial_ratio * pos["qty"]
        gross = (price - pos["entry"]) * d.sign * slice_qty
        fees = self.taker_fee * slice_qty * (pos["entry"] + price)
        pos["partial_pnl"] += gross - fees
        pos["qty"] -= slice_qty
        pos["notional"] = pos["qty"] * pos["entry"]
        pos["partial_done"] = True

    def _accrue_funding(self, pos, t, fr_times, fr_rates) -> None:
        interval_ms = self.funding_hours * 3_600_000
        while t - pos["last_funding_t"] >= interval_ms:
            pos["last_funding_t"] += interval_ms
            rate = self._funding_rate_at(fr_times, fr_rates, pos["last_funding_t"])
            # longs pay positive funding: cost (quote) reduces PnL
            pos["funding_quote"] += rate * pos["notional"] * pos["direction"].sign

    def _funding_rate_at(self, fr_times, fr_rates, t) -> float:
        if fr_times is None or len(fr_times) == 0:
            return 0.0
        idx = int(np.searchsorted(fr_times, t, side="right") - 1)
        return float(fr_rates[idx]) if idx >= 0 else 0.0

    def _realize(self, pos, exit_price, t, reason, liquidated: bool = False) -> Trade:
        d = pos["direction"]
        qty = pos["qty"]
        risk_quote = max(pos["risk"] * qty, 1e-9)
        if liquidated:
            pnl = -abs(pos["entry"] - pos["liq"]) * qty - self.taker_fee * qty * pos["entry"]
            fill = pos["liq"]
        else:
            slip = self.slippage * exit_price
            fill = exit_price - slip * d.sign                  # adverse exit
            gross = (fill - pos["entry"]) * d.sign * qty
            fees = self.taker_fee * qty * (pos["entry"] + fill)
            pnl = gross - fees
        pnl += pos["partial_pnl"] - pos["funding_quote"]
        # dollar-risk denominator uses the original full-size risk for comparability
        full_risk_quote = max(pos["risk"] * (qty + (self.partial_ratio * qty / (1 - self.partial_ratio)
                                                    if pos["partial_done"] else 0.0)), 1e-9)
        r_multiple = pnl / full_risk_quote
        return Trade(symbol=pos["symbol"], direction=d, regime=pos["regime"],
                     entry_time=pos["entry_time"], entry=pos["entry"], exit_time=t,
                     exit=fill, qty=qty, pnl=pnl, r_multiple=r_multiple,
                     exit_reason=reason, liquidated=liquidated)

    # ------------------------------------------------------------------ #
    def _aggregate(self, trades: list[Trade], curve: list[float]) -> BacktestResult:
        res = BacktestResult(trades=trades, equity_curve=curve)
        if not trades:
            res.metrics = {"n_trades": 0, "final_equity": curve[-1] if curve else self.starting_equity}
            return res

        rs = np.array([t.r_multiple for t in trades])
        wins, losses = rs[rs > 0], rs[rs <= 0]
        eq = np.array(curve)
        peak = np.maximum.accumulate(eq)
        max_dd = float(((peak - eq) / peak).max()) if len(eq) else 0.0

        res.metrics = {
            "n_trades": len(trades),
            "win_rate": len(wins) / len(trades),
            "avg_win_r": float(wins.mean()) if len(wins) else 0.0,
            "avg_loss_r": float(losses.mean()) if len(losses) else 0.0,
            "expectancy_r": float(rs.mean()),
            "profit_factor": float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else math.inf,
            "sharpe": float(rs.mean() / rs.std()) if rs.std() > 0 else 0.0,
            "total_return": curve[-1] / self.starting_equity - 1,
            "max_drawdown": max_dd,
            "liquidations": sum(1 for t in trades if t.liquidated),
            "final_equity": curve[-1],
        }
        return res
