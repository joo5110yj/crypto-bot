"""Portfolio risk manager — loose on frequency, strict on survival.

Lets trades happen (no per-hour cap, up to max_positions concurrent, no minimum
R:R on trend trades) but enforces the rules that keep the account alive:
  - daily loss circuit breaker (block new entries for the rest of the UTC day)
  - weekly soft limit (halve size)
  - max total notional exposure
  - correlation guard across the tier-1 majors

State (start-of-day / start-of-week equity, peak) is persisted to SQLite so the
breakers survive restarts and reset correctly on UTC day/week rollover.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from src.models import Direction, TradeSignal
from src.utils.logger import get_logger

log = get_logger("risk_manager")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RiskManager:
    def __init__(self, cfg: dict, majors: list[str] | None = None,
                 db_path: str = ":memory:", starting_equity: float = 0.0):
        self.cfg = cfg
        self.majors = set(majors or [])
        self.daily_limit = float(cfg.get("daily_loss_limit", 4.0)) / 100.0
        self.weekly_limit = float(cfg.get("weekly_loss_limit", 8.0)) / 100.0
        self.max_positions = int(cfg.get("max_positions", 8))
        self.max_same_dir_majors = int(cfg.get("max_same_direction_majors", 3))
        self.max_notional_mult = float(cfg.get("max_total_notional_mult", 20))

        self._conn = sqlite3.connect(db_path)
        self._init_db()
        self._load_or_seed(starting_equity)

    # ------------------------------------------------------------------ #
    def _init_db(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS risk_state ("
            " id INTEGER PRIMARY KEY CHECK (id = 1),"
            " day TEXT, week TEXT,"
            " day_start_equity REAL, week_start_equity REAL,"
            " peak_equity REAL, current_equity REAL)"
        )
        self._conn.commit()

    def _load_or_seed(self, equity: float) -> None:
        row = self._conn.execute("SELECT * FROM risk_state WHERE id = 1").fetchone()
        now = _utc_now()
        if row is None:
            self.day = now.strftime("%Y-%m-%d")
            self.week = f"{now.isocalendar().year}-W{now.isocalendar().week}"
            self.day_start = self.week_start = self.peak = self.equity = equity
            self._persist()
        else:
            (_, self.day, self.week, self.day_start, self.week_start,
             self.peak, self.equity) = row

    def _persist(self) -> None:
        self._conn.execute(
            "INSERT INTO risk_state (id, day, week, day_start_equity, week_start_equity,"
            " peak_equity, current_equity) VALUES (1,?,?,?,?,?,?)"
            " ON CONFLICT(id) DO UPDATE SET day=?, week=?, day_start_equity=?,"
            " week_start_equity=?, peak_equity=?, current_equity=?",
            (self.day, self.week, self.day_start, self.week_start, self.peak, self.equity,
             self.day, self.week, self.day_start, self.week_start, self.peak, self.equity),
        )
        self._conn.commit()

    # ------------------------------------------------------------------ #
    def update_equity(self, equity: float, now: datetime | None = None) -> None:
        """Update equity and roll the daily/weekly anchors on UTC boundaries."""
        now = now or _utc_now()
        day = now.strftime("%Y-%m-%d")
        week = f"{now.isocalendar().year}-W{now.isocalendar().week}"
        if day != self.day:
            self.day, self.day_start = day, equity
            log.info("UTC day rollover — daily breaker reset at equity %.2f", equity)
        if week != self.week:
            self.week, self.week_start = week, equity
            log.info("UTC week rollover — weekly limit reset at equity %.2f", equity)
        self.equity = equity
        self.peak = max(self.peak, equity)
        self._persist()

    # ------------------------------------------------------------------ #
    @property
    def daily_drawdown(self) -> float:
        return (self.day_start - self.equity) / self.day_start if self.day_start else 0.0

    @property
    def weekly_drawdown(self) -> float:
        return (self.week_start - self.equity) / self.week_start if self.week_start else 0.0

    @property
    def drawdown_from_peak(self) -> float:
        return (self.peak - self.equity) / self.peak if self.peak else 0.0

    def size_multiplier(self) -> float:
        """Halve size once the weekly soft limit is breached."""
        return 0.5 if self.weekly_drawdown >= self.weekly_limit else 1.0

    # ------------------------------------------------------------------ #
    def can_trade(self, signal: TradeSignal, open_positions: list[dict],
                  new_notional: float = 0.0) -> tuple[bool, str]:
        """Decide whether `signal` may be opened given current open positions.

        open_positions: list of {"symbol", "direction", "notional"}.
        """
        # 1. Daily loss circuit breaker.
        if self.daily_drawdown >= self.daily_limit:
            return False, f"daily loss breaker: down {self.daily_drawdown:.1%} >= {self.daily_limit:.0%}"

        # 2. Max concurrent positions.
        if len(open_positions) >= self.max_positions:
            return False, f"max positions reached ({self.max_positions})"

        # 3. No duplicate position on the same symbol.
        if any(p["symbol"] == signal.symbol for p in open_positions):
            return False, f"already in a position on {signal.symbol}"

        # 4. Correlation guard across tier-1 majors.
        if signal.symbol in self.majors:
            same_dir = sum(
                1 for p in open_positions
                if p["symbol"] in self.majors and _as_dir(p["direction"]) is signal.direction
            )
            if same_dir >= self.max_same_dir_majors:
                return False, (f"correlation guard: already {same_dir} {signal.direction.value} "
                               f"majors (max {self.max_same_dir_majors})")

        # 5. Total notional exposure cap.
        total_notional = sum(p.get("notional", 0.0) for p in open_positions) + new_notional
        if total_notional > self.max_notional_mult * self.equity:
            return False, (f"total notional {total_notional:.0f} exceeds "
                           f"{self.max_notional_mult}x equity")

        return True, "ok"

    def close(self) -> None:
        self._conn.close()


def _as_dir(d) -> Direction:
    return d if isinstance(d, Direction) else Direction(d)
