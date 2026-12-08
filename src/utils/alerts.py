"""Alert system for the crypto futures bot.

Provides severity-tiered logging (info / warning / critical) with optional
Telegram delivery for critical alerts.  Designed to be maximally robust —
alerts must never raise or crash the bot.
"""
from __future__ import annotations

import os
import logging
from typing import Optional

from src.utils.logger import get_logger

_LOG = get_logger(__name__)

# Telegram endpoint template
_TG_URL = "https://api.telegram.org/bot{token}/sendMessage"


class Alerter:
    """Send severity-tiered alerts to the console/log and optionally Telegram.

    Parameters
    ----------
    cfg:
        Bot settings dict (currently unused for credentials, which come from
        env-vars, but kept for future extensibility like alert throttling).
    """

    def __init__(self, cfg: dict) -> None:
        self._cfg = cfg
        self._token: Optional[str] = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() or None
        self._chat_id: Optional[str] = os.environ.get("TELEGRAM_CHAT_ID", "").strip() or None
        self._configured = bool(self._token and self._chat_id)

        if self._configured:
            _LOG.info("Alerter: Telegram notifications enabled.")
        else:
            _LOG.info("Alerter: Telegram not configured — console/log only.")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def info(self, msg: str) -> None:
        """Log an informational message and print to console."""
        try:
            _LOG.info("[INFO] %s", msg)
            print(f"[INFO] {msg}")
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Alerter.info suppressed exception: %s", exc)

    def warning(self, msg: str) -> None:
        """Log a warning and print to console with WARNING severity."""
        try:
            _LOG.warning("[WARNING] %s", msg)
            print(f"[WARNING] {msg}")
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Alerter.warning suppressed exception: %s", exc)

    def critical(self, msg: str) -> None:
        """Log a critical alert, print to console, and send to Telegram if configured."""
        try:
            _LOG.critical("[CRITICAL] %s", msg)
            print(f"[CRITICAL] {msg}")
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Alerter.critical log/print suppressed exception: %s", exc)

        # Always attempt Telegram — failures are logged but never raised.
        self.send_telegram(f"[CRITICAL] {msg}")

    def send_telegram(self, msg: str) -> bool:
        """POST a message to the configured Telegram chat.

        Returns True on success, False on any error (not configured, network
        failure, bad response, etc.).  Never raises.
        """
        if not self._configured:
            _LOG.debug("send_telegram: not configured, skipping.")
            return False

        try:
            import requests  # local import keeps module importable without requests

            url = _TG_URL.format(token=self._token)
            payload = {"chat_id": self._chat_id, "text": msg, "parse_mode": "Markdown"}
            resp = requests.post(url, json=payload, timeout=5)
            if resp.status_code == 200:
                return True
            _LOG.warning(
                "send_telegram: unexpected status %s — %s",
                resp.status_code,
                resp.text[:200],
            )
            return False
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("send_telegram: error sending message: %s", exc)
            return False
