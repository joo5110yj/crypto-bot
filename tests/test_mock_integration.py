"""End-to-end Phase 1 data layer against the local mock Binance server.

Exercises the real BinanceClient -> DataManager / DerivativesFeed path with no
network and no keys. This is the offline replacement for the live connection gate.
"""
import pytest

from src.data.binance_client import BinanceClient
from src.data.data_manager import DataManager
from src.data.derivatives_feed import DerivativesFeed
from src.data.mock_binance import MockBinanceServer, generate_klines


@pytest.fixture
def mock_url():
    server = MockBinanceServer()
    url = server.start()
    yield url
    server.stop()


@pytest.fixture
def client(mock_url):
    c = BinanceClient("mock-key", "mock-secret", mock_url,
                      max_retries=2, retry_base_delay=0.0)
    yield c
    c.close()


# ---- generator -------------------------------------------------------- #
def test_generate_klines_shape_and_determinism():
    a = generate_klines("BTCUSDT", "1h", limit=100)
    b = generate_klines("BTCUSDT", "1h", limit=100)
    assert len(a) == 100
    assert a == b                      # deterministic per (symbol, interval)
    assert len(a[0]) == 12             # full Binance kline tuple
    # OHLC sane: high >= max(open, close), low <= min(open, close)
    o, h, l, c = float(a[0][1]), float(a[0][2]), float(a[0][3]), float(a[0][4])
    assert h >= max(o, c) and l <= min(o, c)


# ---- client basics ---------------------------------------------------- #
def test_server_time_and_sync(client):
    assert client.get_server_time() > 0
    assert abs(client.sync_time()) < 5000

def test_balance_and_positions(client):
    assert client.get_usdt_balance() == pytest.approx(10000.0)
    assert client.get_positions() == []

def test_exchange_info_has_universe(client):
    info = client.get_exchange_info()
    symbols = {s["symbol"] for s in info["symbols"]}
    assert {"BTCUSDT", "ETHUSDT", "SOLUSDT"} <= symbols


# ---- data manager ----------------------------------------------------- #
def test_data_manager_update_all(client, tmp_path):
    dm = DataManager(client, ["5m", "15m", "1h", "4h"],
                     cache_dir=tmp_path, max_candles=200)
    frames = dm.update_all("BTCUSDT")
    assert set(frames) == {"5m", "15m", "1h", "4h"}
    for tf, df in frames.items():
        assert not df.empty
        assert list(df.columns)[:5] == ["open_time", "open", "high", "low", "close"]
        # closed candles only: last close_time must be in the past
        assert df.iloc[-1]["close_time"] < df.iloc[-1]["close_time"].now(tz="UTC")

def test_data_manager_cache_roundtrip(client, tmp_path):
    dm = DataManager(client, ["1h"], cache_dir=tmp_path, max_candles=200)
    first = dm.update("BTCUSDT", "1h")
    # New manager reading the parquet cache should see the same rows.
    dm2 = DataManager(client, ["1h"], cache_dir=tmp_path, max_candles=200)
    cached = dm2.load_cache("BTCUSDT", "1h")
    assert cached is not None
    assert len(cached) == len(first)

def test_snapshot(client, tmp_path):
    dm = DataManager(client, ["1h", "4h"], cache_dir=tmp_path)
    snap = dm.get_latest_snapshot("ETHUSDT")
    assert set(snap) == {"1h", "4h"}


# ---- derivatives feed ------------------------------------------------- #
def test_funding_and_basis(client):
    feed = DerivativesFeed(client)
    info = feed.get_funding("BTCUSDT")
    assert info.mark_price > 0
    assert isinstance(info.basis, float)

def test_is_funding_expensive(client):
    feed = DerivativesFeed(client, funding_expensive_threshold=0.00005)
    flag, rate = feed.is_funding_expensive("BTCUSDT")
    assert flag is True                 # mock rate 0.0001 > 0.00005
    assert rate == pytest.approx(0.0001)

def test_funding_history(client):
    feed = DerivativesFeed(client)
    hist = feed.funding_history("BTCUSDT", limit=30)
    assert len(hist) == 30
    assert all(isinstance(r, float) for r in hist)

def test_oi_signal_needs_two_reads(client):
    feed = DerivativesFeed(client)
    first = feed.oi_signal("BTCUSDT")
    assert first.bias == "neutral"      # no prior sample
    second = feed.oi_signal("BTCUSDT", price_rising=True)
    assert second.open_interest > 0

def test_projected_funding_cost(client):
    feed = DerivativesFeed(client)
    cost = feed.projected_funding_cost("BTCUSDT", notional=10000, hours_held=24)
    # rate 0.0001 * 10000 * (24/8 intervals) = 3.0
    assert cost == pytest.approx(3.0, rel=0.01)
