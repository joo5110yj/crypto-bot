"""Binance USDT-M Futures REST client.

Handles HMAC-SHA256 signing, server-time synchronisation (prevents -1021),
retry with exponential backoff, and graceful decoding of the error codes we
actually hit in practice. Read-only market-data calls are unsigned; everything
that touches the account is signed.
"""
from __future__ import annotations

import hashlib
import hmac
import time
from typing import Any, Optional
from urllib.parse import urlencode

import requests

from ..utils.logger import get_logger

log = get_logger("binance_client")

# Error codes worth naming. See Binance Futures error-code docs.
ERR_TIMESTAMP = -1021        # timestamp outside recvWindow -> resync time
ERR_NO_NEED_CHANGE_MARGIN = -4046   # margin type already as requested (benign)
ERR_LEVERAGE_NOT_MODIFIED = -4028   # leverage not modified (benign)
ERR_INSUFFICIENT_MARGIN = -2019
ERR_PRICE_FILTER = -4131
BENIGN_CODES = {ERR_NO_NEED_CHANGE_MARGIN, ERR_LEVERAGE_NOT_MODIFIED}


class BinanceAPIError(Exception):
    """A non-benign error returned by the Binance API."""

    def __init__(self, code: int, msg: str, endpoint: str = ""):
        self.code = code
        self.msg = msg
        self.endpoint = endpoint
        super().__init__(f"[{code}] {msg} ({endpoint})")


class BinanceClient:
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        base_url: str,
        recv_window: int = 5000,
        proxy: Optional[str] = None,
        max_retries: int = 5,
        retry_base_delay: float = 0.5,
        timeout: int = 10,
    ):
        self.api_key = api_key
        self.api_secret = api_secret.encode()
        self.base_url = base_url.rstrip("/")
        self.recv_window = recv_window
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.timeout = timeout

        self._session = requests.Session()
        self._session.headers.update({"X-MBX-APIKEY": api_key})
        if proxy:
            self._session.proxies.update({"http": proxy, "https": proxy})

        self._time_offset = 0  # server_time - local_time, in ms
        self.last_used_weight = 0

    # ------------------------------------------------------------------ #
    # Time sync
    # ------------------------------------------------------------------ #
    def sync_time(self) -> int:
        """Compute and store offset between server and local clock."""
        server_time = self._request("GET", "/fapi/v1/time", signed=False)["serverTime"]
        self._time_offset = server_time - int(time.time() * 1000)
        log.debug("Time synced. offset=%dms", self._time_offset)
        return self._time_offset

    def _timestamp(self) -> int:
        return int(time.time() * 1000) + self._time_offset

    # ------------------------------------------------------------------ #
    # Core request machinery
    # ------------------------------------------------------------------ #
    def _sign(self, params: dict[str, Any]) -> str:
        query = urlencode(params)
        return hmac.new(self.api_secret, query.encode(), hashlib.sha256).hexdigest()

    def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[dict[str, Any]] = None,
        signed: bool = False,
    ) -> Any:
        params = {k: v for k, v in (params or {}).items() if v is not None}
        url = self.base_url + endpoint

        attempt = 0
        while True:
            attempt += 1
            call_params = dict(params)
            if signed:
                call_params["timestamp"] = self._timestamp()
                call_params["recvWindow"] = self.recv_window
                call_params["signature"] = self._sign(call_params)

            try:
                resp = self._session.request(
                    method, url, params=call_params, timeout=self.timeout
                )
                self._track_weight(resp)

                if resp.status_code == 200:
                    return resp.json()

                # Non-200: decode Binance error body if present.
                code, msg = self._decode_error(resp)
                if code in BENIGN_CODES:
                    log.debug("Benign API code %d on %s: %s", code, endpoint, msg)
                    return {}
                if code == ERR_TIMESTAMP and attempt <= self.max_retries:
                    log.warning("Timestamp error -1021; resyncing time and retrying.")
                    self.sync_time()
                    continue
                if self._is_retryable(resp.status_code) and attempt <= self.max_retries:
                    self._backoff(attempt, resp)
                    continue
                raise BinanceAPIError(code, msg, endpoint)

            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt <= self.max_retries:
                    log.warning("Network error on %s (attempt %d): %s", endpoint, attempt, exc)
                    self._backoff(attempt)
                    continue
                raise BinanceAPIError(-1, f"network error: {exc}", endpoint) from exc

    def _decode_error(self, resp: requests.Response) -> tuple[int, str]:
        try:
            body = resp.json()
            return int(body.get("code", resp.status_code)), str(body.get("msg", resp.text))
        except ValueError:
            return resp.status_code, resp.text

    @staticmethod
    def _is_retryable(status: int) -> bool:
        # 429 = rate limited, 418 = IP banned (back off), 5xx = server side.
        return status in (429, 418) or 500 <= status < 600

    def _backoff(self, attempt: int, resp: Optional[requests.Response] = None) -> None:
        delay = self.retry_base_delay * (2 ** (attempt - 1))
        if resp is not None and "Retry-After" in resp.headers:
            try:
                delay = max(delay, float(resp.headers["Retry-After"]))
            except ValueError:
                pass
        log.warning("Backing off %.2fs (attempt %d)", delay, attempt)
        time.sleep(delay)

    def _track_weight(self, resp: requests.Response) -> None:
        for header in resp.headers:
            if header.lower().startswith("x-mbx-used-weight"):
                try:
                    self.last_used_weight = int(resp.headers[header])
                except ValueError:
                    pass

    # ------------------------------------------------------------------ #
    # Market data (unsigned)
    # ------------------------------------------------------------------ #
    def get_server_time(self) -> int:
        return self._request("GET", "/fapi/v1/time", signed=False)["serverTime"]

    def get_exchange_info(self) -> dict:
        return self._request("GET", "/fapi/v1/exchangeInfo", signed=False)

    def get_klines(self, symbol: str, interval: str, limit: int = 500,
                   start_time: Optional[int] = None, end_time: Optional[int] = None) -> list:
        return self._request("GET", "/fapi/v1/klines", {
            "symbol": symbol, "interval": interval, "limit": limit,
            "startTime": start_time, "endTime": end_time,
        }, signed=False)

    def get_mark_price(self, symbol: Optional[str] = None) -> Any:
        """premiumIndex returns mark price, index price, and current funding rate."""
        return self._request("GET", "/fapi/v1/premiumIndex",
                             {"symbol": symbol}, signed=False)

    def get_funding_rate(self, symbol: str, limit: int = 30) -> list:
        """Historical funding rate (most recent `limit` intervals)."""
        return self._request("GET", "/fapi/v1/fundingRate",
                             {"symbol": symbol, "limit": limit}, signed=False)

    def get_open_interest(self, symbol: str) -> dict:
        return self._request("GET", "/fapi/v1/openInterest",
                             {"symbol": symbol}, signed=False)

    # ------------------------------------------------------------------ #
    # Account / trading (signed)
    # ------------------------------------------------------------------ #
    def get_balance(self) -> list:
        return self._request("GET", "/fapi/v2/balance", signed=True)

    def get_usdt_balance(self) -> float:
        for asset in self.get_balance():
            if asset.get("asset") == "USDT":
                return float(asset.get("balance", 0.0))
        return 0.0

    def get_positions(self, symbol: Optional[str] = None) -> list:
        data = self._request("GET", "/fapi/v2/positionRisk",
                            {"symbol": symbol}, signed=True)
        return data if isinstance(data, list) else [data]

    def set_leverage(self, symbol: str, leverage: int) -> dict:
        return self._request("POST", "/fapi/v1/leverage",
                            {"symbol": symbol, "leverage": leverage}, signed=True)

    def set_margin_type(self, symbol: str, margin_type: str = "ISOLATED") -> dict:
        # -4046 (already set) is treated as benign in _request.
        return self._request("POST", "/fapi/v1/marginType",
                            {"symbol": symbol, "marginType": margin_type}, signed=True)

    def place_market_order(self, symbol: str, side: str, quantity: float,
                           reduce_only: bool = False) -> dict:
        return self._request("POST", "/fapi/v1/order", {
            "symbol": symbol, "side": side, "type": "MARKET",
            "quantity": quantity, "reduceOnly": str(reduce_only).lower() if reduce_only else None,
        }, signed=True)

    def place_limit_order(self, symbol: str, side: str, quantity: float, price: float,
                          tif: str = "GTC", reduce_only: bool = False) -> dict:
        return self._request("POST", "/fapi/v1/order", {
            "symbol": symbol, "side": side, "type": "LIMIT", "timeInForce": tif,
            "quantity": quantity, "price": price,
            "reduceOnly": str(reduce_only).lower() if reduce_only else None,
        }, signed=True)

    def place_stop_market(self, symbol: str, side: str, stop_price: float,
                          quantity: Optional[float] = None,
                          close_position: bool = True) -> dict:
        """Protective stop. close_position=True closes the whole position on trigger."""
        params: dict[str, Any] = {
            "symbol": symbol, "side": side, "type": "STOP_MARKET",
            "stopPrice": stop_price, "workingType": "MARK_PRICE",
        }
        if close_position:
            params["closePosition"] = "true"
        else:
            params["quantity"] = quantity
            params["reduceOnly"] = "true"
        return self._request("POST", "/fapi/v1/order", params, signed=True)

    def place_take_profit_market(self, symbol: str, side: str, stop_price: float,
                                 quantity: Optional[float] = None,
                                 close_position: bool = True) -> dict:
        params: dict[str, Any] = {
            "symbol": symbol, "side": side, "type": "TAKE_PROFIT_MARKET",
            "stopPrice": stop_price, "workingType": "MARK_PRICE",
        }
        if close_position:
            params["closePosition"] = "true"
        else:
            params["quantity"] = quantity
            params["reduceOnly"] = "true"
        return self._request("POST", "/fapi/v1/order", params, signed=True)

    def cancel_all(self, symbol: str) -> dict:
        return self._request("DELETE", "/fapi/v1/allOpenOrders",
                            {"symbol": symbol}, signed=True)

    def close(self) -> None:
        self._session.close()
