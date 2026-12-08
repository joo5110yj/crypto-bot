"""Cross-sectional momentum paper-trading engine (Phase 5 paper-forward).

Wires the VALIDATED edge — breadth XS momentum + cross-sectional dispersion
filter + per-leg -20% hard stop (RETROSPECTIVE Addendum 5: walk-forward Sharpe
1.41 / maxDD 21.8% / PF 2.23) — into a forward paper-trading loop with its OWN
risk envelope, separate from the directional bot:

  * dollar-neutral book: long top-k, short bottom-k of the ranked universe
  * weekly rebalance (42x 4h bars) gated by the causal dispersion filter
  * HALF size (gross 0.5x equity) so sleeve maxDD ~11% fits a 12% kill margin
  * INTRA-WEEK per-leg -20% stop monitored every tick (the critical new piece:
    the stop must fire in real time between rebalances, not only at rebalance)

THE validation question this harness answers: do the -20% stops fill NEAR -20%
in real conditions, or slip badly? Every stop event records assumed (-20%) vs
realized fill, and `metrics()` reports realized weekly Sharpe vs the 1.41 sim.

Paper/testnet only — no real capital, no real orders. `tick()` is injectable
(takes current prices + a close panel) so it is fully unit-testable; the live
runner (`scripts/xs_paper_trade.py`) bootstraps the panel and polls prices.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models import Direction
from src.utils.logger import get_logger

log = get_logger("xs_paper")

WEEKLY_BARS = 7 * 6          # 42 4h-bars = 1 week
_BARS_PER_YEAR_4H = 6 * 365


@dataclass
class XSPaperConfig:
    lookback_bars: int = WEEKLY_BARS        # 7-day momentum
    k: int = 3                              # long top-k / short bottom-k
    rebalance_bars: int = WEEKLY_BARS       # weekly
    stop_pct: float = 0.20                  # per-leg hard stop (loss fraction)
    size_fraction: float = 0.5              # HALF size -> gross 0.5x equity
    cost: float = 0.0004 + 0.0005           # taker fee + slippage, one-way
    disp_lb: int = 6                        # dispersion return lookback (bars)
    disp_win: int = 60                      # trailing window for the percentile
    disp_pct: float = 0.40                  # sit out below this trailing percentile
    sleeve_dd_limit: float = 0.12           # own kill switch: flatten at 12% sleeve DD


@dataclass
class Leg:
    symbol: str
    side: Direction
    entry: float
    qty: float                  # base-asset quantity (>0)
    opened_at: int              # epoch-ms
    notional: float             # entry notional (USDT)

    def loss_frac(self, mark: float) -> float:
        """Signed return of the position (negative = losing)."""
        return self.side.sign * (mark / self.entry - 1.0)

    def gross_pnl(self, px: float) -> float:
        return self.side.sign * (px - self.entry) * self.qty


@dataclass
class StopEvent:
    symbol: str
    side: str
    entry: float
    assumed_fill: float         # the -20% stop level
    realized_fill: float        # actual price when the breach was detected
    assumed_loss: float         # -stop_pct (e.g. -0.20)
    realized_loss: float        # actual signed return at the fill
    slippage_pp: float          # realized_loss - assumed_loss (negative = worse)
    ts: int


class XSPaperTrader:
    """Forward paper-trading loop for the dispersion-filtered XS momentum book."""

    def __init__(self, universe: list[str], cfg: XSPaperConfig | None = None,
                 starting_equity: float = 10_000.0, journal: Any = None,
                 alerter: Any = None, kill_switch: Any = None) -> None:
        self.universe = list(universe)
        self.cfg = cfg or XSPaperConfig()
        self.starting_equity = float(starting_equity)
        self.equity = float(starting_equity)        # realized cash equity
        self.peak_equity = float(starting_equity)
        self.legs: dict[str, Leg] = {}
        self.stop_events: list[StopEvent] = []
        self.closed_legs: list[dict] = []
        self.weekly_equity: list[float] = [float(starting_equity)]   # at each rebalance
        self.equity_curve: list[float] = [float(starting_equity)]    # mark-to-market, each tick
        self.max_dd = 0.0
        self.bars_since_rebalance = self.cfg.rebalance_bars          # rebalance on first tick
        self.n_rebalances = 0
        self.sat_out = 0
        self._journal = journal
        self._alert = alerter
        self._kill = kill_switch
        if 2 * self.cfg.k > len(self.universe):
            log.warning("universe (%d) < 2k (%d) — selection may be thin",
                        len(self.universe), 2 * self.cfg.k)

    # ------------------------------------------------------------------ #
    # Mark-to-market & accounting
    # ------------------------------------------------------------------ #
    def unrealized(self, prices: dict[str, float]) -> float:
        return sum(lg.gross_pnl(prices[s]) for s, lg in self.legs.items()
                   if prices.get(s, 0.0) > 0)

    def equity_mtm(self, prices: dict[str, float]) -> float:
        return self.equity + self.unrealized(prices)

    def _record_dd(self, eq_mtm: float) -> None:
        self.equity_curve.append(eq_mtm)
        self.peak_equity = max(self.peak_equity, eq_mtm)
        if self.peak_equity > 0:
            self.max_dd = max(self.max_dd, (self.peak_equity - eq_mtm) / self.peak_equity)

    # ------------------------------------------------------------------ #
    # Closing a leg (realize PnL net of close-side fee)
    # ------------------------------------------------------------------ #
    def _close_leg(self, symbol: str, px: float, reason: str, ts: int) -> None:
        lg = self.legs.pop(symbol, None)
        if lg is None:
            return
        gross = lg.gross_pnl(px)
        close_fee = self.cfg.cost * abs(px) * lg.qty
        realized = gross - close_fee
        self.equity += realized
        rec = {"symbol": symbol, "side": lg.side.value, "entry": lg.entry,
               "exit": px, "qty": lg.qty, "pnl": realized, "reason": reason,
               "opened_at": lg.opened_at, "closed_at": ts}
        self.closed_legs.append(rec)
        log.info("XS CLOSE %s %s qty=%.5f @ %.5f pnl=%.2f (%s)",
                 symbol, lg.side.value, lg.qty, px, realized, reason)
        if self._journal:
            try:
                self._journal.record_trade(
                    symbol=symbol, side=lg.side.value, entry=lg.entry, exit=px,
                    qty=lg.qty, pnl=realized, regime="XS", funding_paid=0.0,
                    exit_reason=reason, opened_at=lg.opened_at, closed_at=ts)
            except Exception:  # noqa: BLE001 — journal must never crash the loop
                pass

    def _open_leg(self, symbol: str, side: Direction, px: float,
                  notional: float, ts: int) -> None:
        qty = notional / px
        self.equity -= self.cfg.cost * notional      # open-side fee
        self.legs[symbol] = Leg(symbol, side, px, qty, ts, notional)
        log.info("XS OPEN %s %s qty=%.5f @ %.5f notional=%.2f",
                 symbol, side.value, qty, px, notional)

    # ------------------------------------------------------------------ #
    # 1. Intra-week per-leg stop monitoring (THE critical execution piece)
    # ------------------------------------------------------------------ #
    def check_stops(self, prices: dict[str, float], ts: int) -> list[StopEvent]:
        """Fire any leg whose loss has breached -stop_pct. The fill is realized at
        the CURRENT price (which in a fast crash is past the stop level) — the gap
        between that and the -stop_pct trigger is the slippage we are validating."""
        fired: list[StopEvent] = []
        for symbol in list(self.legs.keys()):
            mark = prices.get(symbol, 0.0)
            if mark <= 0:
                continue
            lg = self.legs[symbol]
            loss = lg.loss_frac(mark)
            if loss <= -self.cfg.stop_pct:
                assumed_fill = lg.entry * (1.0 - lg.side.sign * self.cfg.stop_pct)
                ev = StopEvent(
                    symbol=symbol, side=lg.side.value, entry=lg.entry,
                    assumed_fill=assumed_fill, realized_fill=mark,
                    assumed_loss=-self.cfg.stop_pct, realized_loss=loss,
                    slippage_pp=loss - (-self.cfg.stop_pct), ts=ts)
                self.stop_events.append(ev)
                fired.append(ev)
                self._close_leg(symbol, mark, reason="stop_-20pct", ts=ts)
                if self._alert:
                    self._alert.warning(
                        f"XS stop fired {symbol} {lg.side.value}: assumed "
                        f"{-self.cfg.stop_pct:.0%} realized {loss:.1%} "
                        f"(slip {ev.slippage_pp*100:+.2f}pp)")
        return fired

    # ------------------------------------------------------------------ #
    # 2. Weekly rebalance (dispersion-gated)
    # ------------------------------------------------------------------ #
    def _dispersion_ok(self, panel: pd.DataFrame) -> bool:
        """Causal dispersion filter: trade only when cross-sectional dispersion is
        at/above its trailing percentile (shift(1) -> strictly past data)."""
        if len(panel) < self.cfg.disp_win + self.cfg.disp_lb:
            return True
        disp = panel.pct_change(self.cfg.disp_lb, fill_method=None).std(axis=1)
        thr = disp.shift(1).rolling(self.cfg.disp_win, min_periods=20).quantile(self.cfg.disp_pct)
        d, t = disp.iloc[-1], thr.iloc[-1]
        if not (np.isfinite(d) and np.isfinite(t)):
            return True
        return bool(d >= t)

    def _select(self, panel: pd.DataFrame) -> tuple[list[str], list[str]]:
        """Rank the universe by lookback momentum; long top-k, short bottom-k."""
        cols = [s for s in self.universe if s in panel.columns]
        last = panel[cols].iloc[-1]
        ref = panel[cols].iloc[-1 - self.cfg.lookback_bars]
        mom = (last / ref - 1.0).dropna()
        if len(mom) < 2 * self.cfg.k:
            return [], []
        ranked = mom.sort_values()
        shorts = list(ranked.index[: self.cfg.k])
        longs = list(ranked.index[-self.cfg.k:])
        return longs, shorts

    def rebalance(self, prices: dict[str, float], panel: pd.DataFrame, ts: int) -> None:
        """Rebuild the dollar-neutral book at half size; close legs not retained."""
        self.n_rebalances += 1
        eq = self.equity_mtm(prices)
        self.weekly_equity.append(eq)

        if not self._dispersion_ok(panel):
            self.sat_out += 1
            for s in list(self.legs.keys()):       # sit out: flatten
                if prices.get(s, 0) > 0:
                    self._close_leg(s, prices[s], reason="sit_out_low_dispersion", ts=ts)
            log.info("XS REBALANCE #%d: SIT OUT (low dispersion)", self.n_rebalances)
            if self._journal:
                try:
                    self._journal.record_signal(
                        symbol="XS_BOOK", direction=None, confidence=None,
                        executed=False, reason="sit_out_low_dispersion",
                        regime="XS", ts=ts)
                except Exception:  # noqa: BLE001
                    pass
            return

        longs, shorts = self._select(panel)
        if not longs or not shorts:
            log.info("XS REBALANCE #%d: too few valid names, staying flat", self.n_rebalances)
            return
        target = {s: Direction.LONG for s in longs} | {s: Direction.SHORT for s in shorts}
        leg_notional = eq * self.cfg.size_fraction / (2 * self.cfg.k)   # gross/2/k per leg

        for s in list(self.legs.keys()):           # close dropped / flipped legs
            if target.get(s) != self.legs[s].side and prices.get(s, 0) > 0:
                self._close_leg(s, prices[s], reason="rebalance_exit", ts=ts)
        for s, side in target.items():              # open new legs
            px = prices.get(s, 0.0)
            if px > 0 and s not in self.legs:
                self._open_leg(s, side, px, leg_notional, ts)
        if self._journal:
            try:
                self._journal.record_signal(
                    symbol="XS_BOOK", direction=None, confidence=None, executed=True,
                    reason=f"rebalance L={longs} S={shorts}", regime="XS", ts=ts)
            except Exception:  # noqa: BLE001
                pass
        log.info("XS REBALANCE #%d: long=%s short=%s leg_notional=%.2f",
                 self.n_rebalances, longs, shorts, leg_notional)

    # ------------------------------------------------------------------ #
    # 3. One paper iteration
    # ------------------------------------------------------------------ #
    def tick(self, prices: dict[str, float], panel: pd.DataFrame,
             ts: int | None = None, new_bar: bool = True) -> None:
        """One loop step. `prices`: latest mark per symbol. `panel`: rolling 4h
        close panel (for momentum + dispersion). `new_bar`: whether a fresh 4h bar
        closed since the last tick (advances the rebalance clock)."""
        ts = ts if ts is not None else int(time.time() * 1000)

        self.check_stops(prices, ts)                # stops fire EVERY tick (real-time)

        if new_bar:
            self.bars_since_rebalance += 1
        if self.bars_since_rebalance >= self.cfg.rebalance_bars:
            self.rebalance(prices, panel, ts)
            self.bars_since_rebalance = 0

        eq_mtm = self.equity_mtm(prices)
        self._record_dd(eq_mtm)

        if self._kill is not None:                  # own risk envelope
            dd = (self.peak_equity - eq_mtm) / self.peak_equity if self.peak_equity > 0 else 0.0
            self._kill.check_auto_trip(daily_drawdown=0.0, drawdown_from_peak=dd,
                                       consecutive_errors=0)
            if self._kill.is_active():
                self._flatten(prices, ts)

    def _flatten(self, prices: dict[str, float], ts: int) -> None:
        for s in list(self.legs.keys()):
            if prices.get(s, 0) > 0:
                self._close_leg(s, prices[s], reason="kill_switch_flatten", ts=ts)
        if self._alert:
            self._alert.critical("XS sleeve kill switch tripped — book flattened.")

    # ------------------------------------------------------------------ #
    # Metrics — realized vs the 1.41 sim, and the fill-slippage verdict
    # ------------------------------------------------------------------ #
    def metrics(self) -> dict:
        we = np.array(self.weekly_equity, dtype=float)
        wk_rets = np.diff(we) / we[:-1] if len(we) > 1 else np.array([])
        ppy = _BARS_PER_YEAR_4H / self.cfg.rebalance_bars      # ~52
        sharpe = (float(wk_rets.mean() / wk_rets.std() * math.sqrt(ppy))
                  if len(wk_rets) > 1 and wk_rets.std() > 0 else 0.0)
        slips = [e.slippage_pp for e in self.stop_events]
        wins = [t["pnl"] for t in self.closed_legs if t["pnl"] > 0]
        losses = [-t["pnl"] for t in self.closed_legs if t["pnl"] < 0]
        pf = (sum(wins) / sum(losses)) if losses else (float("inf") if wins else 0.0)
        return {
            "equity": self.equity,
            "total_return": self.equity / self.starting_equity - 1.0,
            "max_drawdown": self.max_dd,
            "weekly_sharpe": sharpe,           # compare to 1.41 sim target
            "n_rebalances": self.n_rebalances,
            "n_sit_out": self.sat_out,
            "n_closed_legs": len(self.closed_legs),
            "profit_factor": pf,
            "n_stops": len(self.stop_events),
            "avg_stop_slippage_pp": float(np.mean(slips) * 100) if slips else 0.0,
            "worst_stop_slippage_pp": float(np.min(slips) * 100) if slips else 0.0,
            "assumed_stop_loss_pct": -self.cfg.stop_pct * 100,
        }

    # ------------------------------------------------------------------ #
    # State persistence — survive process restarts over a multi-week run
    # ------------------------------------------------------------------ #
    def state_dict(self) -> dict:
        return {
            "equity": self.equity, "peak_equity": self.peak_equity, "max_dd": self.max_dd,
            "bars_since_rebalance": self.bars_since_rebalance,
            "n_rebalances": self.n_rebalances, "sat_out": self.sat_out,
            "weekly_equity": self.weekly_equity,
            "legs": {s: {"symbol": lg.symbol, "side": lg.side.value, "entry": lg.entry,
                         "qty": lg.qty, "opened_at": lg.opened_at, "notional": lg.notional}
                     for s, lg in self.legs.items()},
            "stop_events": [vars(e) for e in self.stop_events],
            "closed_legs": self.closed_legs,
        }

    def save_state(self, path: str | Path) -> None:
        """Atomically checkpoint state (write-tmp-then-rename) so a crash mid-write
        cannot corrupt the file. Best-effort: never raises into the trading loop."""
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(p.suffix + ".tmp")
            tmp.write_text(json.dumps(self.state_dict()))
            tmp.replace(p)
        except Exception as exc:  # noqa: BLE001
            log.warning("save_state failed: %s", exc)

    def load_state(self, path: str | Path) -> bool:
        """Restore a prior checkpoint if present. Returns True if state was loaded."""
        p = Path(path)
        if not p.exists():
            return False
        try:
            d = json.loads(p.read_text())
        except Exception as exc:  # noqa: BLE001
            log.warning("load_state failed (%s) — starting fresh", exc)
            return False
        self.equity = d["equity"]
        self.peak_equity = d["peak_equity"]
        self.max_dd = d["max_dd"]
        self.bars_since_rebalance = d["bars_since_rebalance"]
        self.n_rebalances = d["n_rebalances"]
        self.sat_out = d["sat_out"]
        self.weekly_equity = d["weekly_equity"]
        self.equity_curve = [self.equity]
        self.legs = {s: Leg(l["symbol"], Direction(l["side"]), l["entry"],
                            l["qty"], l["opened_at"], l["notional"])
                     for s, l in d["legs"].items()}
        self.stop_events = [StopEvent(**e) for e in d["stop_events"]]
        self.closed_legs = d["closed_legs"]
        log.info("restored XS state: equity=%.2f legs=%d rebals=%d stops=%d",
                 self.equity, len(self.legs), self.n_rebalances, len(self.stop_events))
        return True
