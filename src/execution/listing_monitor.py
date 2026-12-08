"""Forward validator for the listing-short edge (Addendum 13/14).

Monitors Binance USDT-M for NEW perp listings, and for each one simulates the
validated trade — short the day-1 close, cover after N days or on a +30% squeeze
stop — while logging the REAL fill it would get by walking the live order book
(/fapi/v1/depth) at entry and exit. This measures, forward and ongoing, the
deciding number (assumed-vs-realized slippage per side) and confirms stops fire
cleanly on real listings, before any real capital. No orders placed; read-only.

`poll()` is injectable (takes the exchange-info / depth / price the client returns)
so the state machine and the book-walk are fully unit-testable.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.logger import get_logger

log = get_logger("listing_monitor")

DAY_MS = 24 * 3600 * 1000


def book_walk_vwap(levels: list[list[float]], target_notional: float) -> float | None:
    """VWAP fill price to fill `target_notional` USDT against price/qty `levels`
    (bids for a sell, asks for a buy). None if the book is too thin to fill."""
    filled, qty_total = 0.0, 0.0
    for price, qty in levels:
        price, qty = float(price), float(qty)
        lvl_notional = price * qty
        take = min(lvl_notional, target_notional - filled)
        if take <= 0:
            break
        qty_total += take / price
        filled += take
        if filled >= target_notional:
            break
    if filled < target_notional or qty_total <= 0:
        return None
    return filled / qty_total                       # = sum(price*qty) / sum(qty)


def slippage(book: dict, mid: float, target: float, side: str) -> float | None:
    """side='sell' (short entry, hit bids) or 'buy' (cover, hit asks). % vs mid."""
    levels = book.get("bids" if side == "sell" else "asks", [])
    vwap = book_walk_vwap(levels, target)
    if vwap is None or mid <= 0:
        return None
    return (mid - vwap) / mid if side == "sell" else (vwap - mid) / mid


@dataclass
class ListingTrade:
    symbol: str
    onboard_ms: int
    state: str = "WAIT_DAY1"            # WAIT_DAY1 -> ACTIVE -> CLOSED
    entry_price: float = 0.0
    entry_ms: int = 0
    entry_slip: float | None = None
    day1_vol: float = 0.0
    exit_price: float = 0.0
    exit_slip: float | None = None
    exit_reason: str = ""
    net: float | None = None


@dataclass
class ListingMonitorConfig:
    stop_pct: float = 0.30
    hold_days: int = 3
    target_notional: float = 20_000.0
    min_day1_vol: float = 5_000_000.0
    onboard_grace_h: int = 48          # only treat symbols onboarded within this as "new"


class ListingMonitor:
    def __init__(self, client: Any, cfg: ListingMonitorConfig | None = None,
                 state_path: str = "data_cache/listing_state.json",
                 log_path: str = "data_cache/listing_trades.jsonl") -> None:
        self.client = client
        self.cfg = cfg or ListingMonitorConfig()
        self.state_path = Path(state_path)
        self.log_path = Path(log_path)
        self.known: set[str] = set()
        self.trades: dict[str, ListingTrade] = {}
        self.baselined = False
        self._load()

    # ---- USDT-M perpetual universe from exchange info ----
    @staticmethod
    def _usdtm_perps(info: dict) -> dict[str, int]:
        out = {}
        for s in info.get("symbols", []):
            if (s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING"
                    and s.get("quoteAsset") == "USDT"):
                out[s["symbol"]] = int(s.get("onboardDate", 0))
        return out

    def poll(self, now_ms: int | None = None) -> None:
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        try:
            perps = self._usdtm_perps(self.client.get_exchange_info())
        except Exception as exc:  # noqa: BLE001
            log.warning("exchange_info failed: %s", exc)
            return

        if not self.baselined:                      # first run: record existing, act only on NEW
            self.known = set(perps)
            self.baselined = True
            log.info("baselined %d existing USDT-M perps; watching for new listings", len(self.known))
            self._save()
            return

        for sym, onboard in perps.items():           # detect new listings
            if sym in self.known:
                continue
            self.known.add(sym)
            if now - onboard <= self.cfg.onboard_grace_h * 3600 * 1000:
                self.trades[sym] = ListingTrade(symbol=sym, onboard_ms=onboard)
                log.info("NEW LISTING %s (onboard %s)", sym,
                         time.strftime("%Y-%m-%d %H:%M", time.gmtime(onboard / 1000)))

        for sym, tr in list(self.trades.items()):
            try:
                self._advance(tr, now)
            except Exception as exc:  # noqa: BLE001
                log.warning("advance %s failed: %s", sym, exc)
        self._save()

    def _advance(self, tr: ListingTrade, now: int) -> None:
        if tr.state == "WAIT_DAY1":
            if now < tr.onboard_ms + DAY_MS:
                return
            kl = self.client.get_klines(tr.symbol, "4h", limit=10)
            if not kl:
                return
            tr.entry_price = float(kl[-1][4])         # last close = ~day-1 close
            tr.day1_vol = sum(float(k[7]) for k in kl[:6]) if len(kl) >= 6 else 0.0
            tr.entry_ms = now
            book = self.client._request("GET", "/fapi/v1/depth",
                                        {"symbol": tr.symbol, "limit": 100}, signed=False)
            mid = (float(book["bids"][0][0]) + float(book["asks"][0][0])) / 2 if book.get("bids") else tr.entry_price
            tr.entry_slip = slippage(book, mid, self.cfg.target_notional, "sell")
            tr.state = "ACTIVE"
            log.info("ENTER short %s @ %.6f day1vol=%.0f entry_slip=%s", tr.symbol,
                     tr.entry_price, tr.day1_vol,
                     f"{tr.entry_slip*100:.2f}%" if tr.entry_slip is not None else "n/a")
        elif tr.state == "ACTIVE":
            mark = float(self.client.get_mark_price(tr.symbol)["markPrice"])
            stop_price = tr.entry_price * (1 + self.cfg.stop_pct)
            cover_due = now >= tr.entry_ms + self.cfg.hold_days * DAY_MS
            if mark >= stop_price:
                self._close(tr, mark, "stop_+30pct")
            elif cover_due:
                self._close(tr, mark, "cover")

    def _close(self, tr: ListingTrade, mark: float, reason: str) -> None:
        book = self.client._request("GET", "/fapi/v1/depth",
                                    {"symbol": tr.symbol, "limit": 100}, signed=False)
        mid = (float(book["bids"][0][0]) + float(book["asks"][0][0])) / 2 if book.get("bids") else mark
        tr.exit_price = mark
        tr.exit_slip = slippage(book, mid, self.cfg.target_notional, "buy")
        es = tr.entry_slip or 0.0
        xs = tr.exit_slip or 0.0
        gross = (tr.entry_price - tr.exit_price) / tr.entry_price      # short P&L
        tr.net = gross - es - xs - 2 * 0.0004                         # real slippage + fees
        tr.exit_reason = reason
        tr.state = "CLOSED"
        log.info("CLOSE %s %s gross=%.1f%% net=%.1f%% (entry_slip %.2f%% exit_slip %.2f%%)",
                 tr.symbol, reason, gross * 100, tr.net * 100, es * 100, xs * 100)
        self._append_log(tr)
        del self.trades[tr.symbol]

    # ---- persistence ----
    def _append_log(self, tr: ListingTrade) -> None:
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
            tmp.write_text(json.dumps({
                "known": sorted(self.known), "baselined": self.baselined,
                "trades": {s: t.__dict__ for s, t in self.trades.items()}}))
            tmp.replace(self.state_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("save failed: %s", exc)

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            d = json.loads(self.state_path.read_text())
            self.known = set(d.get("known", []))
            self.baselined = d.get("baselined", False)
            self.trades = {s: ListingTrade(**t) for s, t in d.get("trades", {}).items()}
            log.info("restored: %d known, %d active trades", len(self.known), len(self.trades))
        except Exception as exc:  # noqa: BLE001
            log.warning("load failed: %s", exc)

    def metrics(self) -> dict:
        closed = []
        if self.log_path.exists():
            for ln in self.log_path.read_text().splitlines():
                if ln.strip():
                    closed.append(json.loads(ln))
        nets = [c["net"] for c in closed if c.get("net") is not None]
        eslips = [c["entry_slip"] for c in closed if c.get("entry_slip") is not None]
        return {"active": len(self.trades), "closed": len(closed),
                "mean_net": (sum(nets) / len(nets)) if nets else 0.0,
                "win_rate": (sum(1 for n in nets if n > 0) / len(nets)) if nets else 0.0,
                "mean_entry_slip": (sum(eslips) / len(eslips)) if eslips else 0.0}
