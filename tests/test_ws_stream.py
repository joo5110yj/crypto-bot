"""Tests for WSStream — all offline, no live sockets.

Exercises the pure helper methods (_build_stream_path, _parse_kline,
_handle_message, _next_backoff) directly with crafted payloads.
"""
from __future__ import annotations

import json

import pytest

from src.data.ws_stream import WSStream, _BACKOFF_CAP, _BACKOFF_BASE


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def stream():
    """A WSStream with two symbols and two timeframes, no live connection."""
    return WSStream(
        symbols=["BTCUSDT", "ETHUSDT"],
        timeframes=["15m", "1h"],
        window_size=100,
    )


def _make_kline_msg(symbol: str, tf: str, is_closed: bool,
                    open_=100.0, high=110.0, low=90.0, close=105.0, volume=1000.0,
                    open_time=1_000_000, close_time=1_000_900) -> str:
    """Build a combined-stream kline JSON string."""
    return json.dumps({
        "stream": f"{symbol.lower()}@kline_{tf}",
        "data": {
            "e": "kline",
            "s": symbol.upper(),
            "k": {
                "t": open_time,
                "T": close_time,
                "o": str(open_),
                "h": str(high),
                "l": str(low),
                "c": str(close),
                "v": str(volume),
                "x": is_closed,
            },
        },
    })


def _make_mark_msg(symbol: str, mark: float, funding: float) -> str:
    return json.dumps({
        "stream": f"{symbol.lower()}@markPrice@1s",
        "data": {
            "e": "markPriceUpdate",
            "s": symbol.upper(),
            "p": str(mark),
            "r": str(funding),
            "T": 9_999_999,
        },
    })


# ---------------------------------------------------------------------------
# 1. _build_stream_path
# ---------------------------------------------------------------------------

class TestBuildStreamPath:
    def test_contains_kline_streams(self):
        path = WSStream._build_stream_path(["BTCUSDT"], ["15m", "1h"])
        assert "btcusdt@kline_15m" in path
        assert "btcusdt@kline_1h" in path

    def test_contains_mark_price_stream(self):
        path = WSStream._build_stream_path(["BTCUSDT"], ["15m"])
        assert "btcusdt@markprice@1s" in path.lower()

    def test_multiple_symbols(self):
        path = WSStream._build_stream_path(["BTCUSDT", "ETHUSDT"], ["15m"])
        assert "btcusdt@kline_15m" in path
        assert "ethusdt@kline_15m" in path

    def test_streams_joined_by_slash(self):
        path = WSStream._build_stream_path(["BTCUSDT"], ["15m"])
        parts = path.split("/")
        assert len(parts) >= 2

    def test_lowercase_symbols(self):
        """Symbol portion must be lowercase; Binance stream suffixes keep their casing."""
        path = WSStream._build_stream_path(["BTCUSDT"], ["15m"])
        # Symbol itself must be lowercase
        assert "btcusdt" in path
        # Must NOT contain the upper-case symbol prefix
        assert "BTCUSDT" not in path


# ---------------------------------------------------------------------------
# 2. Closed kline — appends window, fires callback
# ---------------------------------------------------------------------------

class TestClosedKline:
    def test_appends_to_window(self, stream):
        msg = _make_kline_msg("BTCUSDT", "15m", is_closed=True,
                              open_=100, high=110, low=90, close=105, volume=50)
        stream._handle_message(msg)
        window = stream.get_window("BTCUSDT", "15m")
        assert len(window) == 1
        assert window[0]["open"] == 100.0
        assert window[0]["high"] == 110.0
        assert window[0]["low"] == 90.0
        assert window[0]["close"] == 105.0
        assert window[0]["volume"] == 50.0

    def test_fires_on_candle_close_callback(self, stream):
        received = []
        stream._on_candle_close = lambda sym, tf, candle: received.append((sym, tf, candle))

        msg = _make_kline_msg("BTCUSDT", "15m", is_closed=True, close=999.0)
        stream._handle_message(msg)

        assert len(received) == 1
        sym, tf, candle = received[0]
        assert sym == "BTCUSDT"
        assert tf == "15m"
        assert candle["close"] == 999.0
        assert candle["closed"] is True

    def test_closed_candle_contains_times(self, stream):
        msg = _make_kline_msg("BTCUSDT", "15m", is_closed=True,
                              open_time=111, close_time=222)
        stream._handle_message(msg)
        candle = stream.get_window("BTCUSDT", "15m")[0]
        assert candle["open_time"] == 111
        assert candle["close_time"] == 222


# ---------------------------------------------------------------------------
# 3. Unclosed kline — does NOT append window or fire callback
# ---------------------------------------------------------------------------

class TestUnclosedKline:
    def test_does_not_append_to_window(self, stream):
        msg = _make_kline_msg("BTCUSDT", "15m", is_closed=False)
        stream._handle_message(msg)
        assert len(stream.get_window("BTCUSDT", "15m")) == 0

    def test_does_not_fire_callback(self, stream):
        called = []
        stream._on_candle_close = lambda *a: called.append(a)
        msg = _make_kline_msg("BTCUSDT", "15m", is_closed=False)
        stream._handle_message(msg)
        assert called == []

    def test_stores_forming_candle(self, stream):
        msg = _make_kline_msg("BTCUSDT", "15m", is_closed=False, close=42.0)
        stream._handle_message(msg)
        forming = stream.get_forming("BTCUSDT", "15m")
        assert forming is not None
        assert forming["close"] == 42.0
        assert forming["closed"] is False


# ---------------------------------------------------------------------------
# 4. markPrice message
# ---------------------------------------------------------------------------

class TestMarkPrice:
    def test_updates_mark_and_funding(self, stream):
        msg = _make_mark_msg("BTCUSDT", mark=30_000.5, funding=0.0001)
        stream._handle_message(msg)
        assert stream.get_mark("BTCUSDT") == pytest.approx(30_000.5)
        assert stream.get_funding("BTCUSDT") == pytest.approx(0.0001)

    def test_fires_on_mark_price_callback(self, stream):
        received = []
        stream._on_mark_price = lambda sym, mark, funding: received.append((sym, mark, funding))

        msg = _make_mark_msg("ETHUSDT", mark=2_000.0, funding=-0.0003)
        stream._handle_message(msg)

        assert len(received) == 1
        sym, mark, funding = received[0]
        assert sym == "ETHUSDT"
        assert mark == pytest.approx(2_000.0)
        assert funding == pytest.approx(-0.0003)


# ---------------------------------------------------------------------------
# 5. Malformed / missing-key messages — no exception raised
# ---------------------------------------------------------------------------

class TestRobustness:
    def test_malformed_json_does_not_raise(self, stream):
        stream._handle_message("{not valid json}")

    def test_missing_data_key_does_not_raise(self, stream):
        stream._handle_message(json.dumps({"stream": "btcusdt@kline_15m"}))

    def test_missing_kline_fields_does_not_raise(self, stream):
        msg = json.dumps({
            "stream": "btcusdt@kline_15m",
            "data": {"e": "kline", "s": "BTCUSDT", "k": {}},
        })
        stream._handle_message(msg)

    def test_empty_string_does_not_raise(self, stream):
        stream._handle_message("")

    def test_none_like_bytes_does_not_raise(self, stream):
        stream._handle_message("null")


# ---------------------------------------------------------------------------
# 6. Exponential back-off
# ---------------------------------------------------------------------------

class TestBackoff:
    def test_grows_exponentially(self):
        s = WSStream(symbols=["BTCUSDT"], timeframes=["15m"])
        delays = [s._next_backoff() for _ in range(5)]
        # Each delay should be >= previous (exponential growth)
        for i in range(1, len(delays)):
            assert delays[i] >= delays[i - 1]

    def test_capped_at_max(self):
        s = WSStream(symbols=["BTCUSDT"], timeframes=["15m"])
        # Exhaust the growth
        for _ in range(20):
            s._next_backoff()
        assert s._next_backoff() == _BACKOFF_CAP

    def test_resets_after_success(self):
        s = WSStream(symbols=["BTCUSDT"], timeframes=["15m"])
        for _ in range(10):
            s._next_backoff()
        s._reset_backoff()
        assert s._backoff_attempt == 0
        first_delay = s._next_backoff()
        assert first_delay == _BACKOFF_BASE

    def test_first_backoff_is_base(self):
        s = WSStream(symbols=["BTCUSDT"], timeframes=["15m"])
        assert s._next_backoff() == _BACKOFF_BASE


# ---------------------------------------------------------------------------
# 7. get_window isolation — different (symbol, tf) keys don't bleed
# ---------------------------------------------------------------------------

class TestWindowIsolation:
    def test_different_tf_isolated(self, stream):
        msg_15m = _make_kline_msg("BTCUSDT", "15m", is_closed=True, close=1.0)
        msg_1h = _make_kline_msg("BTCUSDT", "1h", is_closed=True, close=2.0)
        stream._handle_message(msg_15m)
        stream._handle_message(msg_1h)
        assert len(stream.get_window("BTCUSDT", "15m")) == 1
        assert stream.get_window("BTCUSDT", "15m")[0]["close"] == 1.0
        assert len(stream.get_window("BTCUSDT", "1h")) == 1
        assert stream.get_window("BTCUSDT", "1h")[0]["close"] == 2.0

    def test_different_symbol_isolated(self, stream):
        msg_btc = _make_kline_msg("BTCUSDT", "15m", is_closed=True, close=100.0)
        msg_eth = _make_kline_msg("ETHUSDT", "15m", is_closed=True, close=10.0)
        stream._handle_message(msg_btc)
        stream._handle_message(msg_eth)
        assert stream.get_window("BTCUSDT", "15m")[0]["close"] == 100.0
        assert stream.get_window("ETHUSDT", "15m")[0]["close"] == 10.0

    def test_unknown_key_returns_empty(self, stream):
        assert stream.get_window("XYZUSDT", "99d") == []
