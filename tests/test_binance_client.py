"""Tests for BinanceClient signing, time-sync, and retry behaviour.

Network is fully mocked (requests-mock) — no real API calls, runs offline.
"""
import hashlib
import hmac

import pytest

from src.data.binance_client import BinanceAPIError, BinanceClient

BASE = "https://testnet.binancefuture.com"


@pytest.fixture
def client():
    return BinanceClient(
        api_key="testkey", api_secret="testsecret", base_url=BASE,
        max_retries=3, retry_base_delay=0.0,  # no real sleeping in tests
    )


def test_sign_matches_hmac(client):
    params = {"symbol": "BTCUSDT", "timestamp": 123}
    expected = hmac.new(b"testsecret", b"symbol=BTCUSDT&timestamp=123",
                        hashlib.sha256).hexdigest()
    assert client._sign(params) == expected


def test_sync_time_sets_offset(client, requests_mock):
    import time
    server = int(time.time() * 1000) + 5000
    requests_mock.get(f"{BASE}/fapi/v1/time", json={"serverTime": server})
    offset = client.sync_time()
    assert 4000 < offset < 6000  # ~5s ahead


def test_signed_request_includes_signature(client, requests_mock):
    captured = {}

    def cb(request, context):
        captured["qs"] = request.qs
        return [{"asset": "USDT", "balance": "1000.0"}]

    requests_mock.get(f"{BASE}/fapi/v2/balance", json=cb)
    bal = client.get_usdt_balance()
    assert bal == 1000.0
    assert "signature" in captured["qs"]
    assert "timestamp" in captured["qs"]


def test_benign_margin_code_swallowed(client, requests_mock):
    # -4046 "No need to change margin type" should be treated as success.
    requests_mock.post(f"{BASE}/fapi/v1/marginType", status_code=400,
                       json={"code": -4046, "msg": "No need to change margin type."})
    result = client.set_margin_type("BTCUSDT", "ISOLATED")
    assert result == {}


def test_timestamp_error_triggers_resync_and_retry(client, requests_mock):
    import time
    requests_mock.get(f"{BASE}/fapi/v1/time",
                      json={"serverTime": int(time.time() * 1000)})
    # First balance call returns -1021, second succeeds.
    responses = [
        {"status_code": 400, "json": {"code": -1021, "msg": "timestamp"}},
        {"status_code": 200, "json": [{"asset": "USDT", "balance": "5.0"}]},
    ]
    requests_mock.get(f"{BASE}/fapi/v2/balance", responses)
    assert client.get_usdt_balance() == 5.0


def test_non_retryable_error_raises(client, requests_mock):
    requests_mock.get(f"{BASE}/fapi/v2/balance", status_code=401,
                      json={"code": -2015, "msg": "Invalid API-key."})
    with pytest.raises(BinanceAPIError) as exc:
        client.get_usdt_balance()
    assert exc.value.code == -2015


def test_rate_limit_retries_then_succeeds(client, requests_mock):
    responses = [
        {"status_code": 429, "json": {"code": -1003, "msg": "Too many requests"}},
        {"status_code": 200, "json": {"openInterest": "12345.6"}},
    ]
    requests_mock.get(f"{BASE}/fapi/v1/openInterest", responses)
    oi = client.get_open_interest("BTCUSDT")
    assert oi == {"openInterest": "12345.6"}


def test_weight_header_tracked(client, requests_mock):
    requests_mock.get(f"{BASE}/fapi/v1/time", json={"serverTime": 1},
                      headers={"X-MBX-USED-WEIGHT-1M": "42"})
    client.get_server_time()
    assert client.last_used_weight == 42
