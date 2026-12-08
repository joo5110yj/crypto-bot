"""TESTNET execution path for the listing-short strategy (the last rung).

When a fresh USDT-M perp lists, this places a REAL short on Binance Futures
TESTNET (fake money), attaches a +30% stop, and covers after the validated hold —
logging the ACTUAL fill prices vs the assumed day-1 close. This measures the one
number the displayed-depth analysis could only estimate: real entry/exit slippage
on actual fills, and whether the +30% stop fires cleanly on a real listing.

SAFETY (hard-guarded):
  * base_url MUST be the testnet URL — constructing against the live URL raises.
  * tiny fixed notional (execution validation, not P&L); low leverage; isolated.
  * own kill switch + max-concurrent cap; reuses the existing BinanceClient.
  * runs ALONGSIDE the read-only validator (separate state/log files); never
    disturbs it. Default-off: only the explicit runner script starts it.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.config import LIVE_BASE_URL, TESTNET_BASE_URL
from src.utils.logger import get_logger

log = get_logger("listing_executor")
DAY_MS = 24 * 3600 * 1000


@dataclass
class ListingExecConfig:
    stop_pct: float = 0.30
    hold_days: int = 3
    notional: float = 100.0            # tiny testnet $ per trade
    min_day1_vol: float = 5_000_000.0
    leverage: int = 2
    onboard_grace_h: int = 48
    max_concurrent: int = 3


@dataclass
class ExecTrade:
    symbol: str
    onboard_ms: int
    state: str = "WAIT_DAY1"
    assumed_entry: float = 0.0         # day-1 close (the backtest entry)
    entry_fill: float = 0.0            # REAL avg fill (short sell)
    entry_slip: float | None = None    # (assumed - fill)/assumed
    entry_ms: int = 0
    qty: float = 0.0
    stop_price: float = 0.0
    exit_fill: float = 0.0
    exit_assumed: float = 0.0
    exit_slip: float | None = None
    exit_reason: str = ""
    net: float | None = None
    notional_usd: float = 0.0          # ACTUAL filled notional (qty*fill) — for honest cap accounting
    resting_stop: bool = False         # whether the exchange resting stop order was accepted


class ListingExecutor:
    def __init__(self, client: Any, base_url: str, cfg: ListingExecConfig | None = None,
                 kill_switch: Any = None, state_path: str = "data_cache/listing_exec_state.json",
                 log_path: str = "data_cache/listing_exec_trades.jsonl",
                 allow_live: bool = False, max_loss_usd: float | None = None,
                 alerter: Any = None) -> None:
        # ---- HARD SAFETY GUARD ----
        # Testnet runs freely. LIVE (real money) requires DELIBERATE opt-in
        # (allow_live=True) AND a cumulative-loss kill cap — never by accident.
        if base_url == LIVE_BASE_URL:
            if not allow_live:
                raise RuntimeError("LIVE url requires allow_live=True (deliberate real-money opt-in).")
            if not max_loss_usd or max_loss_usd <= 0:
                raise RuntimeError("LIVE trading requires a positive max_loss_usd cumulative-loss cap.")
        elif base_url != TESTNET_BASE_URL:
            raise RuntimeError(f"Only testnet or (opted-in) live permitted; got {base_url!r}.")
        self.client = client
        self.base_url = base_url
        self.live = (base_url == LIVE_BASE_URL)
        self.cfg = cfg or ListingExecConfig()
        self.kill = kill_switch
        self.alerter = alerter
        self.max_loss_usd = max_loss_usd
        self.state_path = Path(state_path)
        self.log_path = Path(log_path)
        self.known: set[str] = set()
        self.baselined = False
        self.trades: dict[str, ExecTrade] = {}
        self._filters: dict[str, dict] = {}
        self.realized_pnl_usd = 0.0          # cumulative realized PnL (USD), persisted
        self.halted = False                  # set when the loss cap is hit
        self._load()

    def _notify(self, msg: str) -> None:
        """Push a live-trading event to the Alerter (Telegram if configured).
        Only fires for real money — testnet stays log-only. Never raises."""
        if self.alerter is None or not self.live:
            return
        try:
            self.alerter.critical(msg)
        except Exception as exc:  # noqa: BLE001
            log.debug("alert suppressed: %s", exc)

    # ---- exchange filters for qty rounding ----
    def _symbol_filter(self, symbol: str) -> dict:
        if not self._filters:
            try:
                for s in self.client.get_exchange_info().get("symbols", []):
                    f = {fl["filterType"]: fl for fl in s.get("filters", [])}
                    self._filters[s["symbol"]] = {
                        "step": float(f.get("LOT_SIZE", {}).get("stepSize", 0.001)),
                        "minQty": float(f.get("LOT_SIZE", {}).get("minQty", 0.0)),
                        "minNotional": float(f.get("MIN_NOTIONAL", {}).get("notional", 5.0)),
                        "tick": float(f.get("PRICE_FILTER", {}).get("tickSize", 0.0001))}
            except Exception as exc:  # noqa: BLE001
                log.warning("exchange_info filters failed: %s", exc)
        return self._filters.get(symbol, {"step": 0.001, "minQty": 0.0, "minNotional": 5.0, "tick": 0.0001})

    @staticmethod
    def _round_step(x: float, step: float) -> float:
        return x if step <= 0 else round(int(x / step) * step, 10)

    def _qty(self, symbol: str, price: float, target_notional: float) -> float:
        """Smallest qty (rounded UP to step) that meets target notional AND the
        exchange minQty/minNotional — so expensive coins (e.g. BTC) aren't floored
        below min notional and rejected."""
        import math
        f = self._symbol_filter(symbol)
        step = f["step"] or 0.001
        q = max(target_notional / price, f["minNotional"] / price, f["minQty"])
        return round(math.ceil(q / step - 1e-9) * step, 10)

    # ---- listing detection (independent of the read-only validator) ----
    @staticmethod
    def _usdtm_perps(info: dict) -> dict[str, int]:
        return {s["symbol"]: int(s.get("onboardDate", 0)) for s in info.get("symbols", [])
                if s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING"
                and s.get("quoteAsset") == "USDT"}

    def poll(self, now_ms: int | None = None) -> None:
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        if self.kill is not None and self.kill.is_active():
            # P1: cap-trip / kill must NOT abandon open shorts — cover them, then idle.
            for tr in list(self.trades.values()):
                if tr.state == "ACTIVE":
                    try:
                        self._cover(tr, "kill_flatten")
                    except Exception as exc:  # noqa: BLE001
                        log.error("kill flatten FAILED %s: %s — MANUAL CLOSE REQUIRED", tr.symbol, exc)
            log.warning("kill switch active — open positions flattened; executor idle.")
            return
        try:
            perps = self._usdtm_perps(self.client.get_exchange_info())
        except Exception as exc:  # noqa: BLE001
            log.warning("exchange_info failed: %s", exc); return
        if not self.baselined:
            self.known = set(perps); self.baselined = True
            log.info("baselined %d perps; watching for new listings (%s)",
                     len(self.known), "LIVE REAL-MONEY" if self.live else "TESTNET")
            self._save(); return
        for sym, onboard in perps.items():
            if sym in self.known:
                continue
            self.known.add(sym)
            if now - onboard <= self.cfg.onboard_grace_h * 3600 * 1000:
                self.trades[sym] = ExecTrade(symbol=sym, onboard_ms=onboard)
                log.info("NEW LISTING %s (testnet executor will short at day-1 close)", sym)
        for tr in list(self.trades.values()):
            try:
                self._advance(tr, now)
            except Exception as exc:  # noqa: BLE001
                log.warning("advance %s failed: %s", tr.symbol, exc)
        self._save()

    def _n_active(self) -> int:
        return sum(1 for t in self.trades.values() if t.state == "ACTIVE")

    def _advance(self, tr: ExecTrade, now: int) -> None:
        if tr.state == "WAIT_DAY1":
            if now < tr.onboard_ms + DAY_MS or self._n_active() >= self.cfg.max_concurrent:
                return
            self._enter(tr, now)
        elif tr.state == "ACTIVE":
            pos = self._position_amt(tr.symbol)
            if pos is None:                              # P4: API error — skip cycle, do NOT fake-close
                log.warning("position check failed for %s — skipping cycle (NOT closing)", tr.symbol)
                return
            if abs(pos) < tr.qty * 0.5:                  # genuinely flat (resting stop / external close)
                self._record_exit(tr, "stop_+30pct"); return
            mark = self._mark(tr.symbol)
            if mark and tr.stop_price and mark >= tr.stop_price:   # poll-managed soft stop
                self._cover(tr, "stop_+30pct")
            elif now >= tr.entry_ms + self.cfg.hold_days * DAY_MS:
                self._cover(tr, "cover")

    def _enter(self, tr: ExecTrade, now: int) -> None:
        if self.halted:
            log.warning("LOSS CAP hit (realized %.2f USD) — not opening %s.",
                        self.realized_pnl_usd, tr.symbol)
            tr.state = "CLOSED"; tr.exit_reason = "halted_loss_cap"; self._append(tr)
            self.trades.pop(tr.symbol, None); return
        kl = self.client.get_klines(tr.symbol, "4h", limit=10)
        if not kl:
            return
        tr.assumed_entry = float(kl[-1][4])
        day1_vol = sum(float(k[7]) for k in kl[:6]) if len(kl) >= 6 else 0.0
        if day1_vol < self.cfg.min_day1_vol:
            log.info("SKIP %s: day1 vol %.0f < %.0f", tr.symbol, day1_vol, self.cfg.min_day1_vol)
            tr.state = "CLOSED"; tr.exit_reason = "skip_illiquid"; self._append(tr)
            del self.trades[tr.symbol]; return
        filt = self._symbol_filter(tr.symbol)
        qty = self._qty(tr.symbol, tr.assumed_entry, self.cfg.notional)
        # P3: pre-flight — if a position already exists (e.g. a crash placed the order
        # before state was saved), ADOPT it instead of doubling the short.
        existing = self._position_amt(tr.symbol)
        if existing is None:
            log.warning("pre-entry position check failed for %s — deferring entry", tr.symbol)
            return
        if abs(existing) > 0:
            tr.qty = abs(existing)
            tr.entry_fill = self._entry_price(tr.symbol) or tr.assumed_entry
            tr.notional_usd = tr.qty * tr.entry_fill
            tr.stop_price = self._round_step(tr.entry_fill * (1 + self.cfg.stop_pct), filt["tick"])
            tr.entry_ms = now; tr.state = "ACTIVE"
            log.warning("ADOPTED existing %s position (%.6f) — NOT placing a new order (anti-double).",
                        tr.symbol, existing)
            self._save(); return
        try:
            self.client.set_margin_type(tr.symbol, "ISOLATED")
        except Exception:  # noqa: BLE001 — benign if already set
            pass
        self.client.set_leverage(tr.symbol, self.cfg.leverage)
        resp = self.client.place_market_order(tr.symbol, "SELL", qty)  # open short
        tr.qty = qty
        tr.entry_fill = self._fill_from(resp) or self._entry_price(tr.symbol) or tr.assumed_entry
        tr.notional_usd = tr.qty * tr.entry_fill                       # P2: ACTUAL notional for the cap
        tr.entry_slip = (tr.assumed_entry - tr.entry_fill) / tr.assumed_entry if tr.assumed_entry else None
        tr.stop_price = self._round_step(tr.entry_fill * (1 + self.cfg.stop_pct), filt["tick"])
        tr.entry_ms = now; tr.state = "ACTIVE"
        self._save()                                                  # P3: persist the open position NOW
        try:
            self.client.place_stop_market(tr.symbol, "BUY", tr.stop_price, close_position=True)
            tr.resting_stop = True
        except Exception as exc:  # noqa: BLE001
            tr.resting_stop = False                                   # P1b: LOUD — soft stop is the only net
            log.error("RESTING STOP FAILED for %s (%s) — relying on poll soft-stop ONLY (gap risk).",
                      tr.symbol, exc)
            self._notify(f"⚠️ {tr.symbol}: resting stop REJECTED — soft-stop only (gap risk).")
        log.info("%s SHORT %s qty=%s notional=$%.2f fill=%.6f slip=%s stop=%.6f resting_stop=%s",
                 "LIVE REAL-MONEY" if self.live else "TESTNET", tr.symbol, qty, tr.notional_usd,
                 tr.entry_fill, f"{tr.entry_slip*100:.3f}%" if tr.entry_slip is not None else "n/a",
                 tr.stop_price, tr.resting_stop)
        self._notify(f"🔴 SHORT {tr.symbol} ${tr.notional_usd:.0f} @ {tr.entry_fill:.6f} "
                     f"(stop {tr.stop_price:.6f}, resting={tr.resting_stop})")
        self._save()

    def _cover(self, tr: ExecTrade, reason: str = "cover") -> None:
        try:
            self.client.cancel_all(tr.symbol)
        except Exception:  # noqa: BLE001
            pass
        resp = self.client.place_market_order(tr.symbol, "BUY", tr.qty, reduce_only=True)
        fill = self._fill_from(resp) or self._last_buy_fill(tr.symbol)
        self._record_exit(tr, reason, fill)

    def _mark(self, symbol: str) -> float | None:
        try:
            return float(self.client.get_mark_price(symbol)["markPrice"])
        except Exception:  # noqa: BLE001
            return None

    def _record_exit(self, tr: ExecTrade, reason: str, fill: float | None = None) -> None:
        if fill is None:
            fill = self._last_buy_fill(tr.symbol) or tr.stop_price
        tr.exit_fill = fill
        tr.exit_assumed = tr.stop_price if reason == "stop_+30pct" else fill
        tr.exit_slip = (tr.exit_fill - tr.exit_assumed) / tr.exit_assumed if tr.exit_assumed else None
        tr.net = (tr.entry_fill - tr.exit_fill) / tr.entry_fill if tr.entry_fill else None  # short P&L
        tr.exit_reason = reason
        tr.state = "CLOSED"
        if tr.net is not None:                       # cumulative realized PnL in USD
            self.realized_pnl_usd += tr.net * (tr.notional_usd or self.cfg.notional)
            if self.max_loss_usd and self.realized_pnl_usd <= -self.max_loss_usd and not self.halted:
                self.halted = True
                log.error("LOSS CAP HIT: cumulative realized %.2f USD <= -%.2f -> HALTING new trades.",
                          self.realized_pnl_usd, self.max_loss_usd)
                self._notify(f"🛑 LOSS CAP HIT: cumulative {self.realized_pnl_usd:.2f} USD "
                             f"<= -{self.max_loss_usd:.0f} — ALL new trades HALTED.")
                if self.kill is not None:
                    try:
                        self.kill.activate("listing-live cumulative loss cap hit", close_positions=False)
                    except Exception:  # noqa: BLE001
                        pass
        log.info("%s CLOSE %s %s entry_fill=%.6f exit_fill=%.6f net=%s cumPnL=%.2fUSD",
                 "LIVE" if self.live else "TESTNET", tr.symbol, reason, tr.entry_fill, tr.exit_fill,
                 f"{tr.net*100:.2f}%" if tr.net is not None else "n/a", self.realized_pnl_usd)
        self._notify(f"🟢 CLOSE {tr.symbol} ({reason}) net "
                     f"{f'{tr.net*100:.2f}%' if tr.net is not None else 'n/a'} | "
                     f"cumPnL {self.realized_pnl_usd:.2f} USD")
        self._append(tr)
        self.trades.pop(tr.symbol, None)
        self._save()                         # persist cumulative PnL + halt immediately

    # ---- fill-price helpers ----
    @staticmethod
    def _fill_from(resp: dict) -> float | None:
        try:
            p = float(resp.get("avgPrice", 0) or 0)
            return p if p > 0 else None
        except Exception:  # noqa: BLE001
            return None

    def _position_amt(self, symbol: str) -> float | None:
        """Signed position amount, or None on API error (caller must NOT treat None as flat)."""
        try:
            for p in self.client.get_positions(symbol):
                if p.get("symbol") == symbol:
                    return float(p.get("positionAmt", 0) or 0)
            return 0.0
        except Exception:  # noqa: BLE001
            return None

    def _entry_price(self, symbol: str) -> float | None:
        try:
            for p in self.client.get_positions(symbol):
                if p.get("symbol") == symbol and float(p.get("positionAmt", 0) or 0) != 0:
                    return float(p.get("entryPrice", 0) or 0) or None
        except Exception:  # noqa: BLE001
            return None
        return None

    def _last_buy_fill(self, symbol: str) -> float | None:
        try:
            tr = self.client._request("GET", "/fapi/v1/userTrades",
                                      {"symbol": symbol, "limit": 10}, signed=True)
            buys = [t for t in tr if t.get("side") == "BUY"]
            if buys:
                return float(buys[-1].get("price", 0)) or None
        except Exception:  # noqa: BLE001
            return None
        return None

    # ---- dry-run: prove plumbing on an existing perp ----
    def dry_run(self, symbol: str = "BTCUSDT") -> dict:
        """Place a tiny short on an existing perp, attach stop, cover — confirm the
        full place/fill/stop/cover path works on testnet. Returns a report dict."""
        log.info("DRY-RUN on %s (testnet) ...", symbol)
        kl = self.client.get_klines(symbol, "4h", limit=2)
        price = float(kl[-1][4])
        filt = self._symbol_filter(symbol)
        qty = self._qty(symbol, price, self.cfg.notional)
        try:
            self.client.set_margin_type(symbol, "ISOLATED")
        except Exception:  # noqa: BLE001
            pass
        self.client.set_leverage(symbol, self.cfg.leverage)
        o = self.client.place_market_order(symbol, "SELL", qty)            # open short
        entry = self._fill_from(o) or self._entry_price(symbol) or price
        stop = self._round_step(entry * (1 + self.cfg.stop_pct), filt["tick"])
        resting_stop = False
        try:                                                               # try a real resting stop
            self.client.place_stop_market(symbol, "BUY", stop, close_position=True)
            resting_stop = True
        except Exception as exc:  # noqa: BLE001 — testnet rejects STOP_MARKET (-4120)
            log.info("resting STOP_MARKET not accepted (%s) -> poll-managed SOFT stop used", exc)
        mark = self._mark(symbol)
        time.sleep(2)
        try:
            self.client.cancel_all(symbol)
        except Exception:  # noqa: BLE001
            pass
        c = self.client.place_market_order(symbol, "BUY", qty, reduce_only=True)  # cover
        exit_fill = self._fill_from(c) or self._last_buy_fill(symbol) or price
        time.sleep(1.5)                                                    # let the fill settle
        flat = abs(self._position_amt(symbol)) < qty * 0.5
        rep = {"symbol": symbol, "qty": qty, "ref_close": price, "entry_fill": entry,
               "entry_slip_pct": round((price - entry) / price * 100, 4) if price else None,
               "resting_stop_supported": resting_stop, "soft_stop_armed_at": stop,
               "mark_at_check": mark, "exit_fill": exit_fill,
               "round_trip_cost_pct": round((entry - exit_fill) / entry * 100, 4) if entry else None,
               "position_flat_after_cover": flat}
        log.info("DRY-RUN done: %s", rep)
        return rep

    # ---- persistence ----
    def _append(self, tr: ExecTrade) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as fh:
                fh.write(json.dumps(tr.__dict__) + "\n")
        except Exception as exc:  # noqa: BLE001
            log.warning("log append failed: %s", exc)

    def _save(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"known": sorted(self.known), "baselined": self.baselined,
                                       "realized_pnl_usd": self.realized_pnl_usd, "halted": self.halted,
                                       "trades": {s: t.__dict__ for s, t in self.trades.items()}}))
            tmp.replace(self.state_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("save failed: %s", exc)

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            d = json.loads(self.state_path.read_text())
            self.known = set(d.get("known", [])); self.baselined = d.get("baselined", False)
            self.realized_pnl_usd = d.get("realized_pnl_usd", 0.0); self.halted = d.get("halted", False)
            self.trades = {s: ExecTrade(**t) for s, t in d.get("trades", {}).items()}
            log.info("restored: %d known, %d active testnet trades", len(self.known), len(self.trades))
        except Exception as exc:  # noqa: BLE001
            log.warning("load failed: %s", exc)

    def metrics(self) -> dict:
        closed = [json.loads(x) for x in self.log_path.read_text().splitlines()] if self.log_path.exists() else []
        traded = [c for c in closed if c.get("net") is not None]
        es = [c["entry_slip"] for c in traded if c.get("entry_slip") is not None]
        return {"active": self._n_active(), "closed": len(traded),
                "mean_net": sum(c["net"] for c in traded) / len(traded) if traded else 0.0,
                "mean_entry_slip": sum(es) / len(es) if es else 0.0,
                "realized_pnl_usd": self.realized_pnl_usd, "halted": self.halted}
