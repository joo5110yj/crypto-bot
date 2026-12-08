"""Tests for the listing-short forward validator: order-book slippage walk + the
new-listing -> entry -> stop/cover state machine."""
from __future__ import annotations

import pytest

from src.execution.listing_monitor import (
    ListingMonitor, ListingMonitorConfig, book_walk_vwap, slippage,
)

DAY_MS = 24 * 3600 * 1000


def test_book_walk_vwap_basic():
    bids = [[100.0, 10], [99.0, 20], [98.0, 30]]      # $1000, $1980, $2940 per level
    vwap = book_walk_vwap(bids, 1500.0)               # fill $1000@100 + $500@99
    assert vwap == pytest.approx(1500.0 / (10 + 500 / 99), rel=1e-6)


def test_book_walk_too_thin_returns_none():
    assert book_walk_vwap([[100.0, 1]], 1_000_000.0) is None


def test_slippage_sell_and_buy_symmetric():
    book = {"bids": [[100.0, 1000]], "asks": [[101.0, 1000]]}
    mid = 100.5
    assert slippage(book, mid, 5000.0, "sell") == pytest.approx((100.5 - 100.0) / 100.5)
    assert slippage(book, mid, 5000.0, "buy") == pytest.approx((101.0 - 100.5) / 100.5)


class FakeClient:
    def __init__(self):
        self.symbols = [{"symbol": "OLDUSDT", "contractType": "PERPETUAL",
                         "status": "TRADING", "quoteAsset": "USDT", "onboardDate": 1000}]
        self.close = 1.0
        self.mark = 1.0
        self.depth = {"bids": [[0.999, 1e9]], "asks": [[1.001, 1e9]]}  # deep, ~0.05% slip

    def get_exchange_info(self):
        return {"symbols": self.symbols}

    def get_klines(self, sym, interval, limit=500):
        # 10 bars; last close = self.close; quote_volume huge so it passes the vol filter
        return [[0, 1, 1, 1, self.close, 0, 0, 9e9] for _ in range(10)]

    def get_mark_price(self, sym):
        return {"markPrice": str(self.mark)}

    def _request(self, method, path, params, signed=False):
        return self.depth


def test_baseline_then_detect_new_listing():
    c = FakeClient()
    m = ListingMonitor(c, ListingMonitorConfig(), state_path="/tmp/lm_s.json", log_path="/tmp/lm_l.jsonl")
    import os
    for p in ("/tmp/lm_s.json", "/tmp/lm_l.jsonl"):
        if os.path.exists(p):
            os.remove(p)
    m.known.clear(); m.baselined = False; m.trades.clear()

    m.poll(now_ms=10_000)                  # baseline: OLDUSDT recorded, no trades
    assert m.baselined and "OLDUSDT" in m.known and not m.trades

    c.symbols.append({"symbol": "NEWUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                      "quoteAsset": "USDT", "onboardDate": 20_000})
    m.poll(now_ms=20_500)                  # new listing detected, WAIT_DAY1
    assert "NEWUSDT" in m.trades and m.trades["NEWUSDT"].state == "WAIT_DAY1"


def test_entry_then_stop_fires():
    c = FakeClient()
    m = ListingMonitor(c, ListingMonitorConfig(stop_pct=0.30, hold_days=3),
                       state_path="/tmp/lm_s2.json", log_path="/tmp/lm_l2.jsonl")
    import os
    for p in ("/tmp/lm_s2.json", "/tmp/lm_l2.jsonl"):
        if os.path.exists(p):
            os.remove(p)
    m.known = {"OLDUSDT"}; m.baselined = True; m.trades.clear()
    c.symbols.append({"symbol": "NEWUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                      "quoteAsset": "USDT", "onboardDate": 0})
    c.close = 1.0
    m.poll(now_ms=500)                      # register
    m.poll(now_ms=DAY_MS + 1000)           # past day-1 -> ENTER short @ 1.0
    tr = m.trades["NEWUSDT"]
    assert tr.state == "ACTIVE" and tr.entry_price == 1.0
    assert tr.entry_slip == pytest.approx((1.0 - 0.999) / 1.0, abs=1e-4)

    c.mark = 1.35                           # +35% -> squeeze stop (+30%) fires
    m.poll(now_ms=DAY_MS + 2000)
    assert "NEWUSDT" not in m.trades        # closed
    import json
    rec = [json.loads(x) for x in open("/tmp/lm_l2.jsonl") if x.strip()][-1]
    assert rec["exit_reason"] == "stop_+30pct"
    assert rec["net"] < 0                   # short stopped out for a (bounded) loss


def test_state_persists_and_resumes(tmp_path):
    """A restart must load known symbols + active trades from disk and CONTINUE —
    not re-baseline (which would blind it to listings that appeared while down)."""
    sp, lp = str(tmp_path / "s.json"), str(tmp_path / "l.jsonl")
    c = FakeClient()
    m = ListingMonitor(c, ListingMonitorConfig(stop_pct=0.30, hold_days=3), state_path=sp, log_path=lp)
    m.known = {"OLDUSDT"}; m.baselined = True; m.trades.clear()
    c.symbols.append({"symbol": "NEWUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                      "quoteAsset": "USDT", "onboardDate": 0})
    c.close = 1.0
    m.poll(now_ms=500)                      # register NEWUSDT
    m.poll(now_ms=DAY_MS + 1000)           # ENTER -> ACTIVE, state saved

    # --- simulate process death + restart: fresh monitor on the same paths ---
    m2 = ListingMonitor(c, ListingMonitorConfig(stop_pct=0.30, hold_days=3), state_path=sp, log_path=lp)
    assert m2.baselined is True                       # does NOT re-baseline
    assert "OLDUSDT" in m2.known
    assert "NEWUSDT" in m2.trades and m2.trades["NEWUSDT"].state == "ACTIVE"
    assert m2.trades["NEWUSDT"].entry_price == 1.0    # active trade fully restored

    c.mark = 1.35                                      # resumed trade still honors the stop
    m2.poll(now_ms=DAY_MS + 2000)
    assert "NEWUSDT" not in m2.trades
    import json
    rec = [json.loads(x) for x in open(lp) if x.strip()][-1]
    assert rec["exit_reason"] == "stop_+30pct"


def test_cover_profit_after_hold():
    c = FakeClient()
    m = ListingMonitor(c, ListingMonitorConfig(stop_pct=0.30, hold_days=3),
                       state_path="/tmp/lm_s3.json", log_path="/tmp/lm_l3.jsonl")
    import os
    for p in ("/tmp/lm_s3.json", "/tmp/lm_l3.jsonl"):
        if os.path.exists(p):
            os.remove(p)
    m.known = {"OLDUSDT"}; m.baselined = True; m.trades.clear()
    c.symbols.append({"symbol": "NEWUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                      "quoteAsset": "USDT", "onboardDate": 0})
    c.close = 1.0
    m.poll(now_ms=500)
    m.poll(now_ms=DAY_MS + 1000)           # ENTER @ 1.0
    c.mark = 0.85                           # faded -15%
    m.poll(now_ms=DAY_MS + 3 * DAY_MS + 2000)   # cover due
    import json
    rec = [json.loads(x) for x in open("/tmp/lm_l3.jsonl") if x.strip()][-1]
    assert rec["exit_reason"] == "cover"
    assert rec["net"] > 0.10                # ~+15% short gain minus slippage/fees
