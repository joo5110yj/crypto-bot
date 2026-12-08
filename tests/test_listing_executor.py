"""Tests for the listing-short TESTNET executor: hard safety guard, real-order
state machine (entry SELL + stop, cover BUY reduceOnly), and actual-vs-assumed
fill logging. Uses a fake client capturing order calls — no network."""
from __future__ import annotations

import pytest

from src.execution.listing_executor import ListingExecConfig, ListingExecutor
from src.utils.config import LIVE_BASE_URL, TESTNET_BASE_URL

DAY_MS = 24 * 3600 * 1000


def test_refuses_live_url():
    # live URL with no opt-in -> refuse
    with pytest.raises(RuntimeError):
        ListingExecutor(object(), LIVE_BASE_URL)
    # live opt-in but NO loss cap -> refuse
    with pytest.raises(RuntimeError):
        ListingExecutor(object(), LIVE_BASE_URL, allow_live=True)
    # unknown URL -> refuse
    with pytest.raises(RuntimeError):
        ListingExecutor(object(), "https://example.com")


def test_live_allowed_only_with_optin_and_cap(tmp_path):
    ex = ListingExecutor(object(), LIVE_BASE_URL, allow_live=True, max_loss_usd=300.0,
                         state_path=str(tmp_path / "s.json"), log_path=str(tmp_path / "l.jsonl"))
    assert ex.live is True and ex.max_loss_usd == 300.0


def test_cumulative_loss_cap_halts(tmp_path):
    """Losing trades accumulate realized USD loss; at the cap the executor halts
    new trades (and stays halted across a reload)."""
    from src.execution.listing_executor import ExecTrade
    ex = ListingExecutor(object(), LIVE_BASE_URL, ListingExecConfig(notional=50.0),
                         allow_live=True, max_loss_usd=30.0,
                         state_path=str(tmp_path / "s.json"), log_path=str(tmp_path / "l.jsonl"))
    # 2 losing covers of -40% each on $50 notional = -$20 each -> -$40 crosses the -$30 cap
    for k in range(2):
        tr = ExecTrade(symbol=f"X{k}", onboard_ms=0, state="ACTIVE", entry_fill=1.0)
        ex.trades[tr.symbol] = tr
        ex._record_exit(tr, "cover", fill=1.40)        # short loses 40%
    assert ex.realized_pnl_usd == pytest.approx(-40.0)
    assert ex.halted is True
    # reload from disk -> halt persists
    ex2 = ListingExecutor(object(), LIVE_BASE_URL, ListingExecConfig(notional=50.0),
                          allow_live=True, max_loss_usd=30.0,
                          state_path=str(tmp_path / "s.json"), log_path=str(tmp_path / "l.jsonl"))
    assert ex2.halted is True and ex2.realized_pnl_usd == pytest.approx(-40.0)


class FakeClient:
    def __init__(self):
        self.symbols = [{"symbol": "OLDUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                         "quoteAsset": "USDT", "onboardDate": 0}]
        self.close = 2.0
        self.pos_amt = 0.0
        self.orders = []
        self.exinfo = {"symbols": [{"symbol": "NEWUSDT", "filters": [
            {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
            {"filterType": "MIN_NOTIONAL", "notional": "5"},
            {"filterType": "PRICE_FILTER", "tickSize": "0.0001"}]}]}

    def get_exchange_info(self):
        return {"symbols": self.symbols + self.exinfo["symbols"]}

    def get_klines(self, sym, interval, limit=500):
        return [[0, 2, 2, 2, self.close, 0, 0, 9e9] for _ in range(10)]

    def set_margin_type(self, s, m="ISOLATED"):
        return {}

    def set_leverage(self, s, lev):
        self.orders.append(("leverage", s, lev)); return {}

    def place_market_order(self, sym, side, qty, reduce_only=False):
        self.orders.append(("market", sym, side, qty, reduce_only))
        if side == "SELL":
            self.pos_amt = -qty
            return {"avgPrice": "1.98"}            # short filled slightly below close (good)
        self.pos_amt = 0.0
        return {"avgPrice": "1.70"}                # covered lower (profitable short)

    def place_stop_market(self, sym, side, stop_price, close_position=True):
        self.orders.append(("stop", sym, side, stop_price)); return {"orderId": 1}

    def cancel_all(self, sym):
        self.orders.append(("cancel", sym)); return {}

    def get_positions(self, sym=None):
        if getattr(self, "raise_on_positions", False):
            raise RuntimeError("simulated positionRisk API error")
        return [{"symbol": "NEWUSDT", "positionAmt": str(self.pos_amt), "entryPrice": "1.98"}]

    def get_mark_price(self, sym):
        return {"markPrice": str(self.mark)}

    def _request(self, *a, **k):
        return []


def _executor(tmp_path, c):
    return ListingExecutor(c, TESTNET_BASE_URL, ListingExecConfig(notional=100.0),
                           state_path=str(tmp_path / "s.json"), log_path=str(tmp_path / "l.jsonl"))


def test_entry_places_short_and_stop_records_slippage(tmp_path):
    c = FakeClient()
    ex = _executor(tmp_path, c)
    ex.known = {"OLDUSDT"}; ex.baselined = True
    c.symbols.append({"symbol": "NEWUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                      "quoteAsset": "USDT", "onboardDate": 0})
    ex.poll(now_ms=500)                            # register
    ex.poll(now_ms=DAY_MS + 1000)                  # day-1 -> ENTER
    tr = ex.trades["NEWUSDT"]
    assert tr.state == "ACTIVE"
    assert ("market", "NEWUSDT", "SELL", tr.qty, False) in c.orders   # real short placed
    assert any(o[0] == "stop" and o[2] == "BUY" for o in c.orders)    # +30% stop placed
    assert tr.entry_fill == pytest.approx(1.98)
    assert tr.assumed_entry == pytest.approx(2.0)
    assert tr.entry_slip == pytest.approx((2.0 - 1.98) / 2.0)         # assumed vs ACTUAL fill
    assert tr.stop_price == pytest.approx(1.98 * 1.30, abs=1e-3)


def test_cover_after_hold_records_actual_net(tmp_path):
    c = FakeClient()
    ex = _executor(tmp_path, c)
    ex.known = {"OLDUSDT"}; ex.baselined = True
    c.symbols.append({"symbol": "NEWUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                      "quoteAsset": "USDT", "onboardDate": 0})
    ex.poll(now_ms=500)
    ex.poll(now_ms=DAY_MS + 1000)                  # ENTER short @ 1.98
    ex.poll(now_ms=DAY_MS + 3 * DAY_MS + 5000)     # cover due
    assert "NEWUSDT" not in ex.trades
    assert ("cancel", "NEWUSDT") in c.orders
    assert ("market", "NEWUSDT", "BUY", pytest.approx(c.orders[-1][3]), True) in c.orders
    import json
    rec = [json.loads(x) for x in open(tmp_path / "l.jsonl") if x.strip()][-1]
    assert rec["exit_reason"] == "cover"
    assert rec["exit_fill"] == pytest.approx(1.70)
    assert rec["net"] == pytest.approx((1.98 - 1.70) / 1.98)          # real short P&L


def test_stop_fired_detected_when_position_flat(tmp_path):
    c = FakeClient()
    ex = _executor(tmp_path, c)
    ex.known = {"OLDUSDT"}; ex.baselined = True
    c.symbols.append({"symbol": "NEWUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                      "quoteAsset": "USDT", "onboardDate": 0})
    ex.poll(now_ms=500)
    ex.poll(now_ms=DAY_MS + 1000)                  # ENTER
    c.pos_amt = 0.0                                # stop fired -> position flat
    ex.poll(now_ms=DAY_MS + 2000)
    import json
    rec = [json.loads(x) for x in open(tmp_path / "l.jsonl") if x.strip()][-1]
    assert rec["exit_reason"] == "stop_+30pct"


def test_soft_stop_covers_on_mark_breach(tmp_path):
    """Poll-managed soft stop: when mark breaches +30%, cover at market (testnet
    rejects resting STOP_MARKET, so the poller enforces the stop)."""
    c = FakeClient()
    ex = _executor(tmp_path, c)
    ex.known = {"OLDUSDT"}; ex.baselined = True
    c.symbols.append({"symbol": "NEWUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                      "quoteAsset": "USDT", "onboardDate": 0})
    ex.poll(now_ms=500)
    ex.poll(now_ms=DAY_MS + 1000)                  # ENTER short @ 1.98, stop ~2.574
    c.mark = 2.60                                  # +31% -> breaches the +30% soft stop
    c.pos_amt = -ex.trades["NEWUSDT"].qty          # still holding (no resting stop existed)
    ex.poll(now_ms=DAY_MS + 2000)
    assert "NEWUSDT" not in ex.trades
    assert any(o[0] == "market" and o[2] == "BUY" for o in c.orders)   # market cover placed
    import json
    rec = [json.loads(x) for x in open(tmp_path / "l.jsonl") if x.strip()][-1]
    assert rec["exit_reason"] == "stop_+30pct"


def test_loss_cap_uses_actual_notional_not_cfg(tmp_path):
    """P2: cap must count ACTUAL filled notional (qty*fill), not cfg.notional. A trade
    whose actual notional was $100 (minQty overshoot) losing -40% = -$40, crossing the
    $30 cap — the old bug (cfg.notional $50 -> -$20) would NOT have tripped it."""
    from src.execution.listing_executor import ExecTrade
    ex = ListingExecutor(object(), LIVE_BASE_URL, ListingExecConfig(notional=50.0),
                         allow_live=True, max_loss_usd=30.0,
                         state_path=str(tmp_path / "s.json"), log_path=str(tmp_path / "l.jsonl"))
    tr = ExecTrade(symbol="X", onboard_ms=0, state="ACTIVE", entry_fill=1.0, notional_usd=100.0)
    ex.trades["X"] = tr
    ex._record_exit(tr, "cover", fill=1.40)              # -40% on the ACTUAL $100
    assert ex.realized_pnl_usd == pytest.approx(-40.0)   # not -20.0
    assert ex.halted is True


class _RecordingAlerter:
    def __init__(self):
        self.msgs = []
    def info(self, m): self.msgs.append(("info", m))
    def warning(self, m): self.msgs.append(("warning", m))
    def critical(self, m): self.msgs.append(("critical", m))


def test_alerter_fires_on_live_close_and_cap_but_not_on_testnet(tmp_path):
    """Live trading pushes CLOSE + LOSS-CAP events to the Alerter (Telegram if
    configured); testnet stays log-only (self.live gate)."""
    from src.execution.listing_executor import ExecTrade
    al = _RecordingAlerter()
    ex = ListingExecutor(object(), LIVE_BASE_URL, ListingExecConfig(notional=50.0),
                         allow_live=True, max_loss_usd=30.0, alerter=al,
                         state_path=str(tmp_path / "s.json"), log_path=str(tmp_path / "l.jsonl"))
    tr = ExecTrade(symbol="X", onboard_ms=0, state="ACTIVE", entry_fill=1.0, notional_usd=100.0)
    ex.trades["X"] = tr
    ex._record_exit(tr, "cover", fill=1.40)              # -40% loss -> close + cap-hit
    crit = [m for lvl, m in al.msgs if lvl == "critical"]
    assert any("CLOSE X" in m for m in crit)
    assert any("LOSS CAP HIT" in m for m in crit)
    # testnet: same close, alerter present, but _notify is gated on self.live -> silent
    al2 = _RecordingAlerter()
    tex = ListingExecutor(object(), TESTNET_BASE_URL, ListingExecConfig(notional=50.0), alerter=al2,
                          state_path=str(tmp_path / "t.json"), log_path=str(tmp_path / "t.jsonl"))
    tr2 = ExecTrade(symbol="Y", onboard_ms=0, state="ACTIVE", entry_fill=1.0, notional_usd=100.0)
    tex.trades["Y"] = tr2
    tex._record_exit(tr2, "cover", fill=1.10)
    assert al2.msgs == []                                # testnet never alerts


def test_position_amt_none_on_api_error_and_advance_does_not_close(tmp_path):
    """P4: API error -> _position_amt None -> _advance skips, never fake-closes."""
    from src.execution.listing_executor import ExecTrade
    c = FakeClient(); c.raise_on_positions = True
    ex = _executor(tmp_path, c)
    assert ex._position_amt("NEWUSDT") is None
    ex.trades["NEWUSDT"] = ExecTrade(symbol="NEWUSDT", onboard_ms=0, state="ACTIVE",
                                     qty=1.0, entry_fill=1.0, entry_ms=0)
    ex._advance(ex.trades["NEWUSDT"], now=DAY_MS + 1000)
    assert ex.trades["NEWUSDT"].state == "ACTIVE"        # NOT closed
    assert not any(x.strip() for x in open(tmp_path / "l.jsonl")) if (tmp_path / "l.jsonl").exists() else True


def test_preflight_adopts_existing_position_no_double(tmp_path):
    """P3: if a position already exists at entry time (crash-restart), adopt it —
    do NOT place a second SELL."""
    c = FakeClient(); c.pos_amt = -5.0
    ex = _executor(tmp_path, c)
    ex.known = {"OLDUSDT"}; ex.baselined = True
    c.symbols.append({"symbol": "NEWUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                      "quoteAsset": "USDT", "onboardDate": 0})
    ex.poll(now_ms=500)
    ex.poll(now_ms=DAY_MS + 1000)
    tr = ex.trades["NEWUSDT"]
    assert tr.state == "ACTIVE" and tr.qty == 5.0
    assert not any(o[0] == "market" and o[2] == "SELL" for o in c.orders)   # no new short opened


def test_kill_active_covers_open_position_not_abandon(tmp_path):
    """P1: when the kill switch is active, open shorts are COVERED, not abandoned."""
    from src.risk.kill_switch import KillSwitch
    from src.execution.listing_executor import ExecTrade
    c = FakeClient()
    ks = KillSwitch({"kill_drawdown_limit": 1000.0}, flag_path="/tmp/.le_test_kill", client=None)
    ks.deactivate()
    ex = ListingExecutor(c, LIVE_BASE_URL, ListingExecConfig(notional=50.0), kill_switch=ks,
                         allow_live=True, max_loss_usd=300.0,
                         state_path=str(tmp_path / "s.json"), log_path=str(tmp_path / "l.jsonl"))
    ex.baselined = True; ex.known = {"OLDUSDT"}
    ex.trades["NEWUSDT"] = ExecTrade(symbol="NEWUSDT", onboard_ms=0, state="ACTIVE",
                                     qty=10.0, entry_fill=2.0, notional_usd=20.0)
    c.pos_amt = -10.0
    ks.activate("test trip", close_positions=False)
    ex.poll(now_ms=DAY_MS)
    assert "NEWUSDT" not in ex.trades                                   # covered, not left open
    assert any(o[0] == "market" and o[2] == "BUY" for o in c.orders)    # cover order placed
    ks.deactivate()


def test_skips_illiquid_listing(tmp_path):
    c = FakeClient()
    ex = ListingExecutor(c, TESTNET_BASE_URL, ListingExecConfig(notional=100.0, min_day1_vol=1e15),
                         state_path=str(tmp_path / "s2.json"), log_path=str(tmp_path / "l2.jsonl"))
    ex.known = {"OLDUSDT"}; ex.baselined = True
    c.symbols.append({"symbol": "NEWUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                      "quoteAsset": "USDT", "onboardDate": 0})
    ex.poll(now_ms=500)
    ex.poll(now_ms=DAY_MS + 1000)                  # vol below the (huge) floor -> skip
    assert "NEWUSDT" not in ex.trades
    assert not any(o[0] == "market" for o in c.orders)   # NO order placed
