"""Position tracker — keeps a live, in-process view of open USDT-M Futures
positions by polling BinanceClient.get_positions().

Responsibilities:
  - sync(): refresh the cache from the exchange; detect exchange-side closes
    (SL/TP/liquidation) by comparing the new snapshot against the previous one.
  - Persist closed-trade records to a SQLite table `closed_trades`.
  - Log loudly when a close looks like a liquidation.
  - Update MFE / MAE (max favourable / adverse excursion in price terms) each sync.
  - get(symbol) and open_symbols() for consumers.
"""
from __future__ import annotations

import sqlite3
import time
from typing import Any

from src.models import Direction, PositionState
from src.utils.logger import get_logger

log = get_logger("position_tracker")

# If the mark price at close is within this fraction of the liquidation price
# we flag the close as a probable liquidation.
_LIQ_PROXIMITY_THRESHOLD = 0.005   # 0.5 %


class PositionTracker:
    """Tracks open positions and detects exchange-side closures.

    Args:
        client:  BinanceClient (or compatible fake).
        cfg:     Bot configuration dict (reserved for future tuning).
        db_path: SQLite path; use ":memory:" for tests.
    """

    def __init__(self, client: Any, cfg: dict, db_path: str = ":memory:") -> None:
        if client is None:
            raise ValueError("client must not be None")
        self.client = client
        self.cfg = cfg
        self._cache: dict[str, PositionState] = {}   # symbol → PositionState
        self._conn = sqlite3.connect(db_path)
        self._init_db()

    # ------------------------------------------------------------------ #
    # DB setup
    # ------------------------------------------------------------------ #

    def _init_db(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS closed_trades ("
            " id        INTEGER PRIMARY KEY AUTOINCREMENT,"
            " symbol    TEXT NOT NULL,"
            " side      TEXT NOT NULL,"
            " entry     REAL NOT NULL,"
            " exit_price REAL NOT NULL,"
            " pnl       REAL NOT NULL,"
            " reason    TEXT NOT NULL,"
            " ts        INTEGER NOT NULL)"
        )
        self._conn.commit()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def sync(self) -> dict[str, PositionState]:
        """Poll the exchange, refresh the cache, detect closed positions.

        Returns the updated cache (symbol → PositionState) for callers that
        want a one-shot view without storing a reference.
        """
        try:
            raw_positions = self.client.get_positions()
        except Exception as exc:  # noqa: BLE001
            log.error("position_tracker.sync: get_positions failed: %s", exc)
            return dict(self._cache)

        new_cache: dict[str, PositionState] = {}

        for pos in raw_positions:
            amt = float(pos.get("positionAmt", 0) or 0)
            if amt == 0.0:
                continue   # flat position — skip

            symbol = pos["symbol"]
            side = Direction.LONG if amt > 0 else Direction.SHORT
            entry = float(pos.get("entryPrice", 0) or 0)
            mark = float(pos.get("markPrice", 0) or 0)
            upnl = float(pos.get("unRealizedProfit", 0) or 0)
            liq = float(pos.get("liquidationPrice", 0) or 0)

            if entry <= 0:
                log.warning("Skipping %s: entryPrice=%s (invalid)", symbol, entry)
                continue

            # Preserve MFE/MAE from the previous cache entry if it exists.
            prev = self._cache.get(symbol)
            mfe = prev.mfe if prev else 0.0
            mae = prev.mae if prev else 0.0
            stop_price = prev.stop_price if prev else 0.0
            opened_at = prev.opened_at if prev else int(time.time() * 1000)

            # Update MFE / MAE in price terms relative to entry.
            if mark > 0:
                excursion = (mark - entry) * side.sign   # positive = favourable
                mfe = max(mfe, excursion)
                mae = min(mae, excursion)   # mae <= 0; most negative is worst

            state = PositionState(
                symbol=symbol,
                side=side,
                entry=entry,
                qty=abs(amt),
                liquidation_price=liq,
                unrealized_pnl=upnl,
                mark_price=mark,
                mfe=mfe,
                mae=mae,
                stop_price=stop_price,
                opened_at=opened_at,
            )
            new_cache[symbol] = state

        # ── Detect exchange-side closes ───────────────────────────────────
        previously_open = set(self._cache.keys())
        now_open = set(new_cache.keys())
        closed_symbols = previously_open - now_open

        for sym in closed_symbols:
            prev_state = self._cache[sym]
            self._record_close(prev_state)

        self._cache = new_cache
        return dict(self._cache)

    def get(self, symbol: str) -> PositionState | None:
        """Return the cached PositionState for *symbol*, or None if flat."""
        return self._cache.get(symbol)

    def open_symbols(self) -> list[str]:
        """Return a list of symbols with currently tracked open positions."""
        return list(self._cache.keys())

    def close(self) -> None:
        """Close the SQLite connection (call on shutdown)."""
        self._conn.close()

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _record_close(self, state: PositionState) -> None:
        """Persist a closed trade and emit a liquidation warning if warranted."""
        exit_price = state.mark_price or state.entry
        pnl = state.unrealized_pnl

        # Heuristic: probable liquidation when mark was very close to liq price.
        reason = self._guess_close_reason(state)

        if reason == "liquidation":
            log.error(
                "LIQUIDATION? %s %s entry=%.4f mark=%.4f liq=%.4f pnl=%.4f — "
                "buffer logic may have failed!",
                state.symbol, state.side.value,
                state.entry, state.mark_price, state.liquidation_price, pnl,
            )
        else:
            log.info(
                "Position closed (exchange-side) %s %s entry=%.4f exit≈%.4f "
                "pnl=%.4f reason=%s",
                state.symbol, state.side.value, state.entry, exit_price, pnl, reason,
            )

        ts = int(time.time() * 1000)
        try:
            self._conn.execute(
                "INSERT INTO closed_trades (symbol, side, entry, exit_price, pnl, reason, ts)"
                " VALUES (?,?,?,?,?,?,?)",
                (state.symbol, state.side.value, state.entry, exit_price, pnl, reason, ts),
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            log.error("Failed to record closed trade for %s: %s", state.symbol, exc)

    @staticmethod
    def _guess_close_reason(state: PositionState) -> str:
        """Best-effort reason for an unexpected close."""
        mark = state.mark_price
        liq = state.liquidation_price
        if mark > 0 and liq > 0:
            proximity = abs(mark - liq) / mark
            if proximity <= _LIQ_PROXIMITY_THRESHOLD:
                return "liquidation"
        return "unknown"
