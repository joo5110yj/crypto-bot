"""Binance USDT-M Futures combined WebSocket stream.

Subscribes to kline_<tf> and markPrice@1s streams for the given symbols.
Maintains rolling deques of closed candles, fires callbacks on candle close
and mark-price updates, and auto-reconnects with exponential backoff.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Callable, Optional

from websocket import WebSocketApp

from ..utils.logger import get_logger

log = get_logger("ws_stream")

_BASE_URL = "wss://fstream.binance.com/stream?streams="
_BACKOFF_BASE: float = 1.0
_BACKOFF_CAP: float = 60.0


class WSStream:
    """Combined WebSocket stream for kline and markPrice feeds.

    Parameters
    ----------
    symbols:
        Upper- or lower-case ticker symbols, e.g. ``["BTCUSDT", "ETHUSDT"]``.
    timeframes:
        Binance kline intervals, e.g. ``["15m", "1h"]``.
    on_candle_close:
        Called with ``(symbol: str, tf: str, candle: dict)`` when a kline
        closes.  ``candle`` keys: open_time, close_time, open, high, low,
        close, volume.
    on_mark_price:
        Called with ``(symbol: str, mark_price: float, funding_rate: float)``
        on every markPrice@1s tick.
    window_size:
        Maximum number of closed candles kept in memory per (symbol, tf) pair.
    """

    def __init__(
        self,
        symbols: list[str],
        timeframes: list[str],
        on_candle_close: Optional[Callable] = None,
        on_mark_price: Optional[Callable] = None,
        window_size: int = 500,
    ) -> None:
        self._symbols = [s.upper() for s in symbols]
        self._timeframes = list(timeframes)
        self._on_candle_close = on_candle_close
        self._on_mark_price = on_mark_price
        self._window_size = window_size

        # Rolling windows: key = (SYMBOL, tf)
        self._windows: dict[tuple[str, str], deque] = {
            (sym, tf): deque(maxlen=window_size)
            for sym in self._symbols
            for tf in self._timeframes
        }

        # Latest forming (unclosed) candle per (symbol, tf)
        self._forming: dict[tuple[str, str], dict] = {}

        # Latest mark-price / funding per symbol
        self._mark: dict[str, float] = {}
        self._funding: dict[str, float] = {}

        # Backoff state
        self._backoff_attempt: int = 0

        # Thread control
        self._ws: Optional[WebSocketApp] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._stream_path = self._build_stream_path(self._symbols, self._timeframes)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Start the WebSocket in a background daemon thread."""
        if self._thread and self._thread.is_alive():
            log.warning("WSStream already running; ignoring start().")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="ws_stream")
        self._thread.start()
        log.info("WSStream started (streams=%s)", self._stream_path[:120])

    def stop(self) -> None:
        """Signal the background thread to stop and wait for it."""
        log.info("WSStream stopping…")
        self._stop_event.set()
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=5)
        log.info("WSStream stopped.")

    def get_window(self, symbol: str, tf: str) -> list[dict]:
        """Return a snapshot of closed candles for (symbol, tf).

        Returns an empty list if the pair is unknown.
        """
        key = (symbol.upper(), tf)
        buf = self._windows.get(key)
        if buf is None:
            return []
        return list(buf)

    def get_forming(self, symbol: str, tf: str) -> Optional[dict]:
        """Return the current (not yet closed) candle, or None."""
        return self._forming.get((symbol.upper(), tf))

    def get_mark(self, symbol: str) -> Optional[float]:
        """Return the latest mark price for *symbol*, or None."""
        return self._mark.get(symbol.upper())

    def get_funding(self, symbol: str) -> Optional[float]:
        """Return the latest funding rate for *symbol*, or None."""
        return self._funding.get(symbol.upper())

    # ------------------------------------------------------------------ #
    # Pure / testable helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build_stream_path(symbols: list[str], timeframes: list[str]) -> str:
        """Build the ``streams=`` path component for the Binance combined URL.

        Returns the part after ``?streams=``, e.g.
        ``btcusdt@kline_15m/btcusdt@markPrice@1s/ethusdt@kline_15m/...``
        """
        parts: list[str] = []
        for sym in symbols:
            s = sym.lower()
            for tf in timeframes:
                parts.append(f"{s}@kline_{tf}")
            parts.append(f"{s}@markPrice@1s")
        return "/".join(parts)

    @staticmethod
    def _parse_kline(kline_data: dict) -> dict:
        """Convert a Binance kline ``k`` sub-dict to our candle schema.

        Returns a dict with float-converted OHLCV fields plus metadata.
        Raises ``KeyError`` or ``ValueError`` if required fields are absent or
        unparseable — callers should guard accordingly.
        """
        k = kline_data["k"]
        return {
            "open_time": int(k["t"]),
            "close_time": int(k["T"]),
            "open": float(k["o"]),
            "high": float(k["h"]),
            "low": float(k["l"]),
            "close": float(k["c"]),
            "volume": float(k["v"]),
            "closed": bool(k["x"]),
        }

    def _next_backoff(self) -> float:
        """Return the next back-off delay (exponential, capped) and advance the counter."""
        delay = min(_BACKOFF_BASE * (2 ** self._backoff_attempt), _BACKOFF_CAP)
        self._backoff_attempt += 1
        return delay

    def _reset_backoff(self) -> None:
        """Reset the backoff counter after a healthy message is received."""
        self._backoff_attempt = 0

    def _handle_message(self, raw: str) -> None:
        """Parse one raw WebSocket message string and update internal state.

        Designed to be called directly in tests with crafted JSON strings.
        Logs and swallows all parse / key errors to keep the thread alive.
        """
        try:
            envelope = json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            log.warning("Malformed JSON, skipping: %s", exc)
            return

        # Combined stream wraps data in {"stream": "...", "data": {...}}
        try:
            stream_name: str = envelope["stream"]
            data: dict = envelope["data"]
        except (KeyError, TypeError) as exc:
            log.warning("Unexpected envelope structure, skipping: %s", exc)
            return

        self._reset_backoff()

        event_type = data.get("e", "")

        if event_type == "kline":
            self._process_kline(stream_name, data)
        elif event_type == "markPriceUpdate":
            self._process_mark_price(data)
        else:
            log.debug("Unhandled event type '%s' on stream '%s'", event_type, stream_name)

    def _process_kline(self, stream_name: str, data: dict) -> None:
        """Route a kline event: update forming candle; on close, persist + callback."""
        try:
            symbol: str = data["s"].upper()
            candle = self._parse_kline(data)
        except (KeyError, ValueError, TypeError) as exc:
            log.warning("Bad kline data on '%s', skipping: %s", stream_name, exc)
            return

        # Derive timeframe from the stream name, e.g. "btcusdt@kline_15m" -> "15m"
        try:
            tf = stream_name.split("@kline_")[1]
        except IndexError:
            log.warning("Cannot extract timeframe from stream name '%s'", stream_name)
            return

        key = (symbol, tf)

        if candle["closed"]:
            # Persist closed candle into the rolling window
            if key in self._windows:
                self._windows[key].append(candle)
            else:
                # Unexpected (symbol, tf) — create a window on the fly
                log.debug("Creating window on-the-fly for %s/%s", symbol, tf)
                self._windows[key] = deque([candle], maxlen=self._window_size)

            # Clear the forming slot
            self._forming.pop(key, None)

            # Fire callback
            if self._on_candle_close:
                try:
                    self._on_candle_close(symbol, tf, candle)
                except Exception as exc:
                    log.error("on_candle_close callback raised: %s", exc)
        else:
            # Update the forming (incomplete) candle
            self._forming[key] = candle

    def _process_mark_price(self, data: dict) -> None:
        """Update mark/funding state and fire the on_mark_price callback."""
        try:
            symbol: str = data["s"].upper()
            mark = float(data["p"])
            funding = float(data["r"])
        except (KeyError, ValueError, TypeError) as exc:
            log.warning("Bad markPriceUpdate data, skipping: %s", exc)
            return

        self._mark[symbol] = mark
        self._funding[symbol] = funding

        if self._on_mark_price:
            try:
                self._on_mark_price(symbol, mark, funding)
            except Exception as exc:
                log.error("on_mark_price callback raised: %s", exc)

    # ------------------------------------------------------------------ #
    # WebSocket lifecycle (background thread)
    # ------------------------------------------------------------------ #

    def _run_loop(self) -> None:
        """Reconnect loop — runs in the background thread."""
        url = _BASE_URL + self._stream_path

        while not self._stop_event.is_set():
            log.info("Connecting to %s…", url[:80])
            self._ws = WebSocketApp(
                url,
                on_message=self._on_ws_message,
                on_error=self._on_ws_error,
                on_close=self._on_ws_close,
                on_open=self._on_ws_open,
            )
            try:
                self._ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as exc:
                log.error("run_forever raised unexpectedly: %s", exc)

            if self._stop_event.is_set():
                break

            delay = self._next_backoff()
            log.warning("WebSocket disconnected; reconnecting in %.1fs…", delay)
            # Interruptible sleep: check every second
            deadline = time.monotonic() + delay
            while time.monotonic() < deadline and not self._stop_event.is_set():
                time.sleep(min(1.0, deadline - time.monotonic()))

    def _on_ws_open(self, ws: WebSocketApp) -> None:
        log.info("WebSocket connection opened.")

    def _on_ws_message(self, ws: WebSocketApp, message: str) -> None:
        self._handle_message(message)

    def _on_ws_error(self, ws: WebSocketApp, error: Exception) -> None:
        log.warning("WebSocket error: %s", error)

    def _on_ws_close(self, ws: WebSocketApp, close_status_code, close_msg) -> None:
        log.info("WebSocket closed (code=%s msg=%s)", close_status_code, close_msg)
