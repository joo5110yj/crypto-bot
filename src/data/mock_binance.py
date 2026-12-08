"""Local mock of the Binance USDT-M Futures REST API.

Lets us exercise the *real* BinanceClient (signing, time-sync, retry, parsing)
end-to-end with zero real keys and zero network. Spin up MockBinanceServer,
point the client's base_url at it, and every endpoint we use responds with
realistic, deterministic data.

Reused by: scripts/test_connection.py --mock, integration tests, and (via
generate_klines) the Phase-2 backtester's synthetic-data path.

Signatures are NOT validated — the point is to test our side, not Binance's.
"""
from __future__ import annotations

import json
import math
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# Interval -> milliseconds. Mirrors data_manager.INTERVAL_MINUTES.
_INTERVAL_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
}

# Rough seed prices so synthetic data looks plausible per symbol.
_SEED_PRICE = {
    "BTCUSDT": 65000.0, "ETHUSDT": 3200.0, "SOLUSDT": 150.0, "BNBUSDT": 580.0,
    "XRPUSDT": 0.55, "DOGEUSDT": 0.13, "AVAXUSDT": 28.0, "LINKUSDT": 15.0,
}
_DEFAULT_PRICE = 100.0

UNIVERSE = list(_SEED_PRICE.keys())


# ---------------------------------------------------------------------- #
# Synthetic market data
# ---------------------------------------------------------------------- #
def generate_klines(symbol: str, interval: str, limit: int = 500,
                    end_time: int | None = None, seed: int | None = None,
                    trend: float = 0.0, vol: float = 0.01) -> list:
    """Deterministic random-walk OHLCV in Binance kline format.

    `trend` nudges drift per bar (e.g. 0.001 = gentle uptrend); `vol` is the
    per-bar volatility fraction. Seeded by symbol so repeated calls are stable.
    """
    step = _INTERVAL_MS.get(interval, 3_600_000)
    end_time = end_time or int(time.time() * 1000)
    # Align so the last candle is fully closed (close_time just passed).
    last_open = (end_time // step) * step - step
    rng = random.Random(seed if seed is not None else hash((symbol, interval)) & 0xFFFFFFFF)

    price = _SEED_PRICE.get(symbol, _DEFAULT_PRICE)
    candles = []
    open_time = last_open - step * (limit - 1)
    for _ in range(limit):
        drift = trend * price
        shock = rng.gauss(0, vol) * price
        close = max(price + drift + shock, price * 0.5)
        high = max(price, close) * (1 + abs(rng.gauss(0, vol / 2)))
        low = min(price, close) * (1 - abs(rng.gauss(0, vol / 2)))
        volume = abs(rng.gauss(1000, 300))
        close_time = open_time + step - 1
        candles.append([
            open_time,
            f"{price:.8f}", f"{high:.8f}", f"{low:.8f}", f"{close:.8f}",
            f"{volume:.8f}", close_time,
            f"{volume * close:.8f}", int(abs(rng.gauss(500, 100))),
            f"{volume * 0.5:.8f}", f"{volume * close * 0.5:.8f}", "0",
        ])
        price = close
        open_time += step
    return candles


def _exchange_info() -> dict:
    """Minimal exchangeInfo with the filters Phase 3 sizing needs."""
    symbols = []
    for sym in UNIVERSE:
        px = _SEED_PRICE[sym]
        tick = 0.0001 if px < 1 else (0.001 if px < 100 else 0.01)
        step = 1.0 if px < 1 else (0.1 if px < 100 else 0.001)
        symbols.append({
            "symbol": sym, "pair": sym, "contractType": "PERPETUAL",
            "status": "TRADING", "baseAsset": sym[:-4], "quoteAsset": "USDT",
            "pricePrecision": 8, "quantityPrecision": 3,
            "filters": [
                {"filterType": "PRICE_FILTER", "tickSize": f"{tick:.8f}"},
                {"filterType": "LOT_SIZE", "stepSize": f"{step:.8f}", "minQty": f"{step:.8f}"},
                {"filterType": "MIN_NOTIONAL", "notional": "5"},
            ],
        })
    return {"timezone": "UTC", "serverTime": int(time.time() * 1000), "symbols": symbols}


def _premium_index(symbol: str | None) -> dict | list:
    def one(sym: str) -> dict:
        mark = _SEED_PRICE.get(sym, _DEFAULT_PRICE)
        return {
            "symbol": sym,
            "markPrice": f"{mark:.8f}",
            "indexPrice": f"{mark * 0.9998:.8f}",
            "lastFundingRate": "0.00010000",
            "nextFundingTime": int(time.time() * 1000) + 3_600_000,
            "time": int(time.time() * 1000),
        }
    if symbol:
        return one(symbol)
    return [one(s) for s in UNIVERSE]


def _funding_history(symbol: str, limit: int) -> list:
    now = int(time.time() * 1000)
    rng = random.Random(hash(symbol) & 0xFFFFFFFF)
    return [
        {"symbol": symbol,
         "fundingRate": f"{rng.gauss(0.0001, 0.0002):.8f}",
         "fundingTime": now - i * 28_800_000}
        for i in range(limit, 0, -1)
    ]


def _open_interest(symbol: str) -> dict:
    base = _SEED_PRICE.get(symbol, _DEFAULT_PRICE)
    return {"symbol": symbol, "openInterest": f"{base * 1000:.8f}",
            "time": int(time.time() * 1000)}


# ---------------------------------------------------------------------- #
# HTTP handler
# ---------------------------------------------------------------------- #
class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence default stderr logging
        pass

    def _send(self, payload, status: int = 200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("X-MBX-USED-WEIGHT-1M", "1")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _route(self, method: str):
        parsed = urlparse(self.path)
        path = parsed.path
        q = {k: v[0] for k, v in parse_qs(parsed.query).items()}

        # --- unsigned market data ---
        if path == "/fapi/v1/time":
            return self._send({"serverTime": int(time.time() * 1000)})
        if path == "/fapi/v1/exchangeInfo":
            return self._send(_exchange_info())
        if path == "/fapi/v1/klines":
            return self._send(generate_klines(
                q.get("symbol", "BTCUSDT"), q.get("interval", "1h"),
                int(q.get("limit", 500)),
                int(q["endTime"]) if "endTime" in q else None))
        if path == "/fapi/v1/premiumIndex":
            return self._send(_premium_index(q.get("symbol")))
        if path == "/fapi/v1/fundingRate":
            return self._send(_funding_history(q.get("symbol", "BTCUSDT"),
                                               int(q.get("limit", 30))))
        if path == "/fapi/v1/openInterest":
            return self._send(_open_interest(q.get("symbol", "BTCUSDT")))

        # --- signed account/trading (signature ignored) ---
        if path == "/fapi/v2/balance":
            return self._send([
                {"asset": "USDT", "balance": "10000.00000000",
                 "availableBalance": "10000.00000000", "crossWalletBalance": "10000.00000000"},
            ])
        if path == "/fapi/v2/positionRisk":
            return self._send([])
        if path == "/fapi/v1/leverage":
            return self._send({"leverage": int(q.get("leverage", 10)),
                               "maxNotionalValue": "1000000", "symbol": q.get("symbol")})
        if path == "/fapi/v1/marginType":
            return self._send({"code": 200, "msg": "success"})
        if path == "/fapi/v1/order":
            return self._send({
                "orderId": int(time.time() * 1000) % 1_000_000,
                "symbol": q.get("symbol"), "status": "FILLED",
                "avgPrice": _premium_index(q.get("symbol")).get("markPrice", "0"),
                "executedQty": q.get("quantity", "0"),
                "type": q.get("type"), "side": q.get("side"),
            })
        if path == "/fapi/v1/allOpenOrders":
            return self._send({"code": 200, "msg": "The operation of cancel all open order is done."})

        self._send({"code": -1121, "msg": f"Unknown endpoint {path}"}, status=404)

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def do_DELETE(self):
        self._route("DELETE")


# ---------------------------------------------------------------------- #
# Server wrapper
# ---------------------------------------------------------------------- #
class MockBinanceServer:
    """Threaded mock server. Use as a context manager:

        with MockBinanceServer() as base_url:
            client = BinanceClient("k", "s", base_url)
            ...
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self._thread: threading.Thread | None = None
        host, port = self._httpd.server_address
        self.base_url = f"http://{host}:{port}"

    def start(self) -> str:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=2)

    def __enter__(self) -> str:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
