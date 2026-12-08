"""Kill switch — the most reliable code in the repo, kept deliberately simple.

A file flag (.kill_switch_active) persists across restarts: while it exists the
bot opens no new positions. Activating cancels all open orders and market-closes
all positions. Auto-trips on catastrophic conditions.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from src.utils.logger import get_logger

log = get_logger("kill_switch")


class KillSwitch:
    def __init__(self, cfg: dict, flag_path: str | Path = ".kill_switch_active", client=None):
        self.cfg = cfg
        self.flag_path = Path(flag_path)
        self.client = client
        self.daily_limit = float(cfg.get("daily_loss_limit", 4.0)) / 100.0
        self.daily_mult = float(cfg.get("kill_daily_loss_multiplier", 2))
        self.dd_limit = float(cfg.get("kill_drawdown_limit", 12.0)) / 100.0
        self.max_errors = int(cfg.get("max_consecutive_errors", 3))

    # ------------------------------------------------------------------ #
    def is_active(self) -> bool:
        return self.flag_path.exists()

    def reason(self) -> str:
        if not self.is_active():
            return ""
        try:
            return json.loads(self.flag_path.read_text()).get("reason", "unknown")
        except (ValueError, OSError):
            return "unknown"

    def activate(self, reason: str, close_positions: bool = True) -> None:
        """Trip the switch: persist the flag, then flatten everything."""
        self.flag_path.write_text(json.dumps({"reason": reason, "ts": int(time.time())}))
        log.error("KILL SWITCH ACTIVATED: %s", reason)
        if close_positions and self.client is not None:
            self._flatten()

    def deactivate(self) -> None:
        if self.flag_path.exists():
            self.flag_path.unlink()
            log.warning("Kill switch deactivated (flag removed).")

    # ------------------------------------------------------------------ #
    def _flatten(self) -> None:
        """Cancel all orders and market-close every open position. Best-effort."""
        try:
            positions = self.client.get_positions()
        except Exception as exc:  # noqa: BLE001
            log.error("Kill switch could not fetch positions: %s", exc)
            return
        for p in positions:
            amt = float(p.get("positionAmt", 0) or 0)
            if amt == 0:
                continue
            symbol = p["symbol"]
            side = "SELL" if amt > 0 else "BUY"   # opposite side to close
            try:
                self.client.cancel_all(symbol)
                self.client.place_market_order(symbol, side, abs(amt), reduce_only=True)
                log.error("Kill switch closed %s (%s %s)", symbol, side, abs(amt))
            except Exception as exc:  # noqa: BLE001
                log.error("Kill switch failed to close %s: %s", symbol, exc)

    # ------------------------------------------------------------------ #
    def check_auto_trip(self, daily_drawdown: float, drawdown_from_peak: float,
                        consecutive_errors: int) -> bool:
        """Return True and activate if any catastrophic condition is met."""
        if daily_drawdown >= self.daily_mult * self.daily_limit:
            self.activate(f"daily loss {daily_drawdown:.1%} >= "
                          f"{self.daily_mult}x breaker ({self.daily_mult * self.daily_limit:.0%})")
            return True
        if drawdown_from_peak >= self.dd_limit:
            self.activate(f"drawdown from peak {drawdown_from_peak:.1%} >= {self.dd_limit:.0%}")
            return True
        if consecutive_errors >= self.max_errors:
            self.activate(f"{consecutive_errors} consecutive main-loop errors")
            return True
        return False
