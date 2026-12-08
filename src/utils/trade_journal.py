"""Trade journal — persists signals, closed trades, and daily equity summaries
to a local SQLite database so the dashboard and post-analysis tools have a
durable, queryable record of everything the bot did.

Usage::

    journal = TradeJournal()          # opens / creates data_cache/trade_journal.db
    journal.record_signal(...)
    journal.record_trade(...)
    journal.record_daily_summary(...)
    rows = journal.recent_trades(20)  # newest-first list[dict]
    summary = journal.stats()
    journal.close()
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from src.utils.logger import get_logger

log = get_logger("trade_journal")


class TradeJournal:
    """Append-only journal for bot activity: signals, trades, daily summaries.

    Args:
        db_path: Path to the SQLite database file.  Defaults to
            ``data_cache/trade_journal.db``.  Use ``":memory:"`` for tests.
            The parent directory is created automatically if it does not exist.
    """

    def __init__(self, db_path: str = "data_cache/trade_journal.db") -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()
        log.debug("TradeJournal opened at %s", db_path)

    # ------------------------------------------------------------------ #
    # Schema
    # ------------------------------------------------------------------ #

    def _init_db(self) -> None:
        """Create tables if they do not already exist."""
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS signals (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                ts        INTEGER,
                symbol    TEXT,
                direction TEXT,
                confidence REAL,
                executed  INTEGER,
                reason    TEXT,
                regime    TEXT
            );

            CREATE TABLE IF NOT EXISTS trades (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol       TEXT,
                side         TEXT,
                entry        REAL,
                exit         REAL,
                qty          REAL,
                pnl          REAL,
                regime       TEXT,
                funding_paid REAL,
                exit_reason  TEXT,
                opened_at    INTEGER,
                closed_at    INTEGER
            );

            CREATE TABLE IF NOT EXISTS daily_summary (
                day          TEXT PRIMARY KEY,
                equity       REAL,
                pnl          REAL,
                n_trades     INTEGER,
                win_rate     REAL,
                max_drawdown REAL
            );
            """
        )
        self._conn.commit()

    # ------------------------------------------------------------------ #
    # Write helpers
    # ------------------------------------------------------------------ #

    def record_signal(
        self,
        symbol: str,
        direction: str | None,
        confidence: float | None,
        executed: bool,
        reason: str,
        regime: str | None = None,
        ts: int | None = None,
    ) -> None:
        """Persist a trading signal (executed or rejected).

        Args:
            symbol:     Instrument, e.g. ``"BTCUSDT"``.
            direction:  ``"LONG"``, ``"SHORT"``, or ``None``.
            confidence: Signal score 0–100 (or None if unavailable).
            executed:   ``True`` if the signal led to an order.
            reason:     Human-readable reason string.
            regime:     Market regime at signal time (``"TRENDING"`` etc.).
            ts:         Epoch-ms timestamp; defaults to now.
        """
        now_ms = ts if ts is not None else int(time.time() * 1000)
        try:
            self._conn.execute(
                "INSERT INTO signals (ts, symbol, direction, confidence, executed, reason, regime)"
                " VALUES (?,?,?,?,?,?,?)",
                (now_ms, symbol, direction, confidence, int(executed), reason, regime),
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            log.error("record_signal failed for %s: %s", symbol, exc)

    def record_trade(
        self,
        symbol: str,
        side: str,
        entry: float,
        exit: float,
        qty: float,
        pnl: float,
        regime: str | None,
        funding_paid: float,
        exit_reason: str,
        opened_at: int,
        closed_at: int,
    ) -> None:
        """Persist a completed (closed) trade.

        Args:
            symbol:       Instrument, e.g. ``"ETHUSDT"``.
            side:         ``"LONG"`` or ``"SHORT"``.
            entry:        Entry price.
            exit:         Exit price.
            qty:          Quantity traded (absolute value, in base asset).
            pnl:          Realised PnL in USDT (positive = profit).
            regime:       Market regime label or ``None``.
            funding_paid: Total funding fees charged while the position was open.
            exit_reason:  How the trade closed, e.g. ``"tp"``, ``"sl"``, ``"trailing"``.
            opened_at:    Epoch-ms when the position was opened.
            closed_at:    Epoch-ms when the position was closed.
        """
        try:
            self._conn.execute(
                "INSERT INTO trades"
                " (symbol, side, entry, exit, qty, pnl, regime, funding_paid,"
                "  exit_reason, opened_at, closed_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (symbol, side, entry, exit, qty, pnl, regime, funding_paid,
                 exit_reason, opened_at, closed_at),
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            log.error("record_trade failed for %s: %s", symbol, exc)

    def record_daily_summary(
        self,
        day: str,
        equity: float,
        pnl: float,
        n_trades: int,
        win_rate: float,
        max_drawdown: float,
    ) -> None:
        """Upsert the daily equity/performance summary for *day*.

        If a row for *day* already exists it is overwritten, so this is safe to
        call multiple times throughout the day (e.g. end-of-day recalc).

        Args:
            day:          ISO date string, e.g. ``"2025-01-15"``.
            equity:       End-of-day (or latest) account equity in USDT.
            pnl:          Total realised PnL for the day.
            n_trades:     Number of trades closed on the day.
            win_rate:     Fraction of winning trades (0–1).
            max_drawdown: Maximum intra-day drawdown (fraction, 0–1).
        """
        try:
            self._conn.execute(
                "INSERT INTO daily_summary (day, equity, pnl, n_trades, win_rate, max_drawdown)"
                " VALUES (?,?,?,?,?,?)"
                " ON CONFLICT(day) DO UPDATE SET"
                "   equity=excluded.equity,"
                "   pnl=excluded.pnl,"
                "   n_trades=excluded.n_trades,"
                "   win_rate=excluded.win_rate,"
                "   max_drawdown=excluded.max_drawdown",
                (day, equity, pnl, n_trades, win_rate, max_drawdown),
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            log.error("record_daily_summary failed for day=%s: %s", day, exc)

    # ------------------------------------------------------------------ #
    # Read helpers (newest first)
    # ------------------------------------------------------------------ #

    def recent_trades(self, limit: int = 50) -> list[dict]:
        """Return up to *limit* most-recently-closed trades, newest first.

        Returns:
            A list of dicts keyed by column name.
        """
        cur = self._conn.execute(
            "SELECT * FROM trades ORDER BY closed_at DESC, id DESC LIMIT ?",
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]

    def recent_signals(self, limit: int = 50) -> list[dict]:
        """Return up to *limit* most-recent signals, newest first.

        Returns:
            A list of dicts keyed by column name.
        """
        cur = self._conn.execute(
            "SELECT * FROM signals ORDER BY ts DESC, id DESC LIMIT ?",
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]

    def daily_summaries(self, limit: int = 30) -> list[dict]:
        """Return up to *limit* daily summaries, most-recent day first.

        Returns:
            A list of dicts keyed by column name.
        """
        cur = self._conn.execute(
            "SELECT * FROM daily_summary ORDER BY day DESC LIMIT ?",
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]

    def stats(self) -> dict:
        """Aggregate statistics across all recorded trades.

        Returns:
            A dict with keys:
            ``n_trades``, ``n_wins``, ``win_rate``, ``total_pnl``,
            ``avg_pnl``, ``total_funding_paid``.
            All values are zero / 0.0 when no trades have been recorded.
        """
        cur = self._conn.execute(
            "SELECT"
            "  COUNT(*)                     AS n_trades,"
            "  SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS n_wins,"
            "  SUM(pnl)                     AS total_pnl,"
            "  AVG(pnl)                     AS avg_pnl,"
            "  SUM(funding_paid)            AS total_funding_paid"
            " FROM trades"
        )
        row = cur.fetchone()
        n_trades = row["n_trades"] or 0
        n_wins = row["n_wins"] or 0
        total_pnl = row["total_pnl"] or 0.0
        avg_pnl = row["avg_pnl"] or 0.0
        total_funding_paid = row["total_funding_paid"] or 0.0
        win_rate = (n_wins / n_trades) if n_trades > 0 else 0.0
        return {
            "n_trades": n_trades,
            "n_wins": n_wins,
            "win_rate": win_rate,
            "total_pnl": total_pnl,
            "avg_pnl": avg_pnl,
            "total_funding_paid": total_funding_paid,
        }

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()
        log.debug("TradeJournal closed")
