# Crypto Futures Bot — Design Spec
**Date:** 2026-06-06  
**Status:** Approved

---

## Overview

Regime-adaptive Binance USDT-M Futures trading bot. Switches between trend-following (primary) and mean-reversion (secondary) strategies based on detected market regime. Sits out in chaotic/volatile conditions. Uses funding rate and open interest as first-class signals. 10x leverage max per trade with fixed-risk sizing and mandatory liquidation-buffer validation.

**Risk philosophy:** aggressive on exits and frequency, disciplined on sizing and liquidation distance. Winners run; the account never dies.

---

## Architecture

### Module Layout

```
crypto-bot/
├── src/
│   ├── models.py                  ← shared typed dataclasses (TradeSignal, RegimeState, OrderResult, PositionState)
│   ├── data/
│   │   ├── binance_client.py      ← REST client, HMAC signing, retry, rate limits
│   │   ├── data_manager.py        ← OHLCV cache across 5m/15m/1h/4h, parquet
│   │   ├── derivatives_feed.py    ← funding rate, OI, mark/last basis
│   │   └── ws_stream.py           ← WebSocket kline + markPrice streams
│   ├── analysis/
│   │   ├── indicators.py          ← EMA, MACD, Supertrend, ADX, RSI, ATR, BB, Keltner
│   │   ├── regime.py              ← TRENDING / RANGING / CHAOTIC classifier
│   │   ├── trend_module.py        ← MTF trend signals, trailing flag, no fixed TP
│   │   ├── meanrev_module.py      ← Bollinger fade, tight TP at midline
│   │   ├── funding_filter.py      ← block/shrink on crowded funding, OI confirmation
│   │   ├── signal_generator.py    ← regime → module → filter → TradeSignal + confidence
│   │   └── backtester.py          ← bar-by-bar sim: fees, funding, liquidation
│   ├── risk/
│   │   ├── position_sizer.py      ← fixed-risk sizing, liquidation buffer validation
│   │   ├── risk_manager.py        ← circuit breakers, correlation guard, SQLite state
│   │   ├── exit_manager.py        ← trailing stop, partial scale, emergency close
│   │   └── kill_switch.py         ← file-flag persistence, auto-trip, CLI
│   ├── execution/
│   │   ├── order_manager.py       ← TradeSignal → Binance orders, fill confirmation
│   │   └── position_tracker.py    ← position state, liquidation detection, SQLite log
│   └── utils/
│       ├── config.py              ← load settings.yaml + .env
│       ├── logger.py              ← structured logging via rich
│       └── trade_journal.py       ← SQLite: trades, daily_summary, signals tables
├── config/
│   ├── settings.yaml              ← all tunables (ADX thresholds, ATR multiplier, risk%)
│   └── instruments.yaml           ← symbol universe with liquidity_tier
├── tests/
├── scripts/
│   ├── test_connection.py
│   ├── run_backtest.py
│   ├── daily_report.py
│   ├── dashboard.py               ← rich live dashboard, 30s refresh
│   ├── paper_trade_check.py
│   ├── integration_test.py
│   └── kill.py
├── main.py                        ← --testnet (default) / --live flags
├── requirements.txt
└── .env.example
```

### Shared Models (`src/models.py`)

Defined first so parallel-built modules share the same interface:

- `TradeSignal` — symbol, direction, entry, stop, trailing_flag, tp (optional), confidence 0–100, reasons[], timestamp
- `RegimeState` — regime (TRENDING/RANGING/CHAOTIC), strength 0–100, since_n_candles
- `OrderResult` — order_id, fill_price, qty, fees, timestamp, status
- `PositionState` — symbol, side, entry, qty, unrealized_pnl, liquidation_price, accrued_funding, mfe, mae

---

## Data Layer

### Binance Client (`src/data/binance_client.py`)
- HMAC-SHA256 signed requests, `timestamp` + `recvWindow`
- Auto server-time sync (`/fapi/v1/time`) to prevent `-1021` errors
- Optional `proxies=` param for geo-blocked IPs (configured in `.env` if needed)
- Market data: `get_klines`, `get_mark_price`, `get_funding_rate`, `get_open_interest`, `get_exchange_info`
- Trading: `set_leverage`, `set_margin_type(ISOLATED)`, `get_balance`, `get_positions`, `place_market_order`, `place_limit_order`, `place_stop_market`, `place_take_profit_market`, `cancel_all`
- Retry with exponential backoff; handles `-1021`, `-2019`, `-4131`, `-4131` gracefully
- Rate-limit awareness via weight headers

### Data Manager (`src/data/data_manager.py`)
- Fetches and caches OHLCV for timeframes **5m, 15m, 1h, 4h**
- Incremental updates (fetch only new candles)
- Local parquet/CSV cache for fast restarts
- Gap/duplicate validation
- `get_latest_snapshot(symbol)` → all timeframes at once

### Derivatives Feed (`src/data/derivatives_feed.py`)
- Per-symbol: current funding rate + next funding time, 30-interval funding history, OI + 24h change, mark vs last price (basis)
- `is_funding_expensive(symbol, threshold=0.0005)` — crowded-side flag
- `oi_signal(symbol)` — rising OI + rising price = longs piling in; returns bias hint
- `projected_funding_cost(symbol, notional, hours_held)` — for edge budgeting

### WebSocket Stream (`src/data/ws_stream.py`)
- Subscribe to kline + markPrice streams for all symbols
- Maintains rolling in-memory windows
- Emits candle-close events to drive the analysis loop
- Auto-reconnect with exponential backoff

---

## Analysis Engine

### Indicators (`src/analysis/indicators.py`)
- Trend: EMA (9, 21, 50, 200), MACD (12,26,9), Supertrend (10,3), ADX (14)
- Momentum: RSI (14), Stochastic RSI, ROC, volume-weighted momentum
- Volatility: ATR (14), Bollinger Bands (20,2), Keltner (20,2)
- Volume: SMA(20) and current-vs-average ratio
- `calculate_all(df)` → flat snapshot dict; each indicator also returns bullish/bearish/neutral tag
- Uses pandas-ta

### Regime Detector (`src/analysis/regime.py`) — core edge
- **TRENDING:** ADX > 25 AND EMA stack aligned (9>21>50 or inverse) AND Supertrend agrees
- **RANGING:** ADX < 20 AND price oscillating inside stable Bollinger band width
- **CHAOTIC:** ATR spike > 2× its 20-period average, OR funding rate at extreme, OR liquidation-driven wick detected
- Returns `RegimeState(regime, strength 0-100, since_n_candles)`
- In CHAOTIC, bot sits out entirely

### Trend Module (`src/analysis/trend_module.py`)
- Active only when regime == TRENDING
- Multi-timeframe alignment: 4h+1h for direction, 15m for entry trigger
- Entry: pullback-then-resume OR Supertrend flip in trend direction
- Confirm: RSI not exhausted, volume rising
- Output: TradeSignal with wide ATR-based stop (1.5× ATR), `manage_with_trailing=True`, no fixed TP
- Goal: catch trends and not cut them early

### Mean-Reversion Module (`src/analysis/meanrev_module.py`)
- Active only when regime == RANGING
- Fade Bollinger-band extremes back to midline
- Entry: short upper band / long lower band when RSI confirms exhaustion + price stalls
- Output: TradeSignal with tight TP (midline), tight stop (just past the band)
- Smaller size than trend trades; never fires in TRENDING

### Funding Filter (`src/analysis/funding_filter.py`)
- Block/shrink new LONGs when funding is extremely positive (crowded longs) and vice versa
- Feed `oi_signal()` as confirmation bonus when OI agrees with trade direction
- Reject trades where projected funding cost > X% of expected move (configurable)

### Signal Generator (`src/analysis/signal_generator.py`)
- Reads regime → routes to the allowed module → applies funding/sentiment filter
- Confidence scoring: base from MTF alignment + bonuses (OI agreement, volume, momentum) − penalties (against higher-TF trend, expensive funding, low liquidity tier)
- Minimum confidence threshold: 60 (configurable in settings.yaml)
- Logs every signal AND every rejection with reason

### Backtester (`src/analysis/backtester.py`)
- Bar-by-bar simulation over ≥6 months of data
- Realistic: taker fees (0.04%), slippage, funding payments every 8h on open positions, leverage, liquidation simulation
- Tracks: trades, win rate, avg win/loss, profit factor, max drawdown, Sharpe, expectancy, liquidation count
- Goal: positive expectancy with trend winners intact and **zero liquidations**
- All tunables in settings.yaml; re-run after each config change

---

## Risk Management

### Position Sizer (`src/risk/position_sizer.py`)
- `risk_amount = equity * risk_percent` (default 1%, hard cap 2%)
- `qty = risk_amount / abs(entry - stop_loss)`, rounded DOWN to symbol step size
- At 10x leverage: stop must sit within 60% of liquidation distance — rejects trade if not
- Tier-2 alts sized at half tier-1 risk
- ISOLATED margin always

### Risk Manager (`src/risk/risk_manager.py`)
- **Loose (lets trades happen):** no per-hour trade cap; up to 8 concurrent positions; no minimum R:R gate on trend trades
- **Strict (keeps you alive):**
  - Daily loss circuit breaker: 4% of starting equity → block new entries rest of UTC day
  - Weekly soft limit: 8% → halve size
  - Max total notional exposure cap
  - Correlation guard: no more than 3 same-direction positions across BTC/ETH/SOL/BNB
  - Every position must pass liquidation-buffer check
- `can_trade(signal) → (bool, reason)`
- State persisted to SQLite
- `reset_daily()` / `reset_weekly()` on UTC rollover

### Exit Manager (`src/execution/exit_manager.py`)
- **Trend trades:** trail by 1.5× ATR; move to breakeven at +1R; partial scale (30% at +2R, 70% trails)
- **Optional pyramiding** (config-gated): add small unit at fresh higher-TF high, combined stop still inside liquidation buffer
- **Mean-rev trades:** exit at midline TP, no trailing
- **Emergency:** close immediately if funding flips violently against position OR ATR spikes to CHAOTIC
- Run exit checks every 15–30s
- Max hold time cap to prevent funding bleed on stalled positions
- Exit checks run on separate tick from signal generation

### Kill Switch (`src/risk/kill_switch.py`)
- `activate()` → cancel all orders + market-close all positions
- File-flag persistence (`.kill_switch_active`) survives restarts
- CLI via `scripts/kill.py --force`
- Auto-trips when: daily loss hits 2× circuit breaker (8%), drawdown from peak > 12%, or 3 consecutive main-loop errors
- Kept dead simple — most reliable code in the repo

---

## Execution

### Order Manager (`src/execution/order_manager.py`)
- `execute_signal(signal) → OrderResult`
- Sequence: `set_leverage` → `set_margin_type(ISOLATED)` → market/limit entry → attach SL (stop-market) → attach TP (take-profit-market, mean-rev only)
- Confirms fills, logs order_id / fill price / fees / funding at entry
- Handles rejections gracefully: insufficient margin, min-notional, reduce-only errors

### Position Tracker (`src/execution/position_tracker.py`)
- Polls positions every 30–60s (or user-data WebSocket)
- Maintains local state: entry, size, unrealized PnL, current liquidation price, accrued funding, MFE/MAE
- Detects exchange-side closes (SL/TP/liquidation hit)
- Records closed trades to SQLite
- Alerts loudly on any liquidation — means buffer logic failed

---

## Main Loop (`main.py`)

```
Boot:
  config → client (time sync) → DataManager → DerivativesFeed
  → SignalGenerator → RiskManager (load SQLite state) → ExitManager
  → kill switch check

On each candle close:
  → update DataManager
  → ExitManager.check_all_positions()
  → PositionTracker.sync()
  → RiskManager.update_equity()
  → for each symbol:
      regime → module → funding filter → signal
      if RiskManager.can_trade(): size → execute
  → heartbeat log every 5 min

Error handling:
  → catch-all; 3 consecutive errors → kill switch auto-trip
  → Ctrl+C: save state, do NOT close positions
```

Flags: `--testnet` (default), `--live`

---

## Monitoring

### Trade Journal (`src/utils/trade_journal.py`)
SQLite tables: `trades` (regime at entry, funding paid, exit reason), `daily_summary`, `signals` (executed + rejected with reason).

### Dashboard (`scripts/dashboard.py`)
rich live table, 30s refresh: equity/PnL/drawdown/win rate, open positions with **distance to liquidation per position**, today's activity, regime per symbol, risk limit status lights.

### Alerts
Deferred to Phase 5. Destinations: log + console always; optional Telegram (BOT_TOKEN + CHAT_ID) added then.

---

## Symbol Universe (`config/instruments.yaml`)

| Symbol | Tier |
|--------|------|
| BTCUSDT | 1 |
| ETHUSDT | 1 |
| SOLUSDT | 1 |
| BNBUSDT | 1 |
| XRPUSDT | 1 |
| DOGEUSDT | 2 |
| AVAXUSDT | 2 |
| LINKUSDT | 2 |

Tier 1 = full risk. Tier 2 = half risk. Correlation guard applies across tier-1 majors.

---

## Key Tunables (`config/settings.yaml`)

| Parameter | Default | Notes |
|-----------|---------|-------|
| `risk_percent` | 1.0% | Hard cap 2% |
| `max_leverage` | 10 | Reduced to 5x in Phase 6 live start |
| `max_positions` | 8 | |
| `daily_loss_limit` | 4% | Circuit breaker |
| `weekly_loss_limit` | 8% | Size halved |
| `kill_drawdown_limit` | 12% | Kill switch |
| `adx_trending_threshold` | 25 | |
| `adx_ranging_threshold` | 20 | |
| `atr_chaotic_multiplier` | 2.0 | ATR spike detection |
| `atr_stop_multiplier` | 1.5 | Trend trade stop width |
| `atr_trail_multiplier` | 1.5 | Trailing stop distance |
| `partial_exit_ratio` | 0.30 | Take 30% at +2R |
| `min_confidence` | 60 | Signal minimum |
| `funding_expensive_threshold` | 0.0005 | |
| `liquidation_buffer_pct` | 0.60 | Stop ≤ 60% of liq distance |

---

## Build Strategy

### Phase 1 (Steps 1–5): Sequential
Scaffold → Binance client → DataManager → DerivativesFeed → `models.py` → test_connection.

**Gate:** `python scripts/test_connection.py` must print "Connection successful!" before Phase 2.

### Phase 2 (Steps 6–11): Parallel agents
After `models.py` is defined, agents build simultaneously:
- Agent A: `indicators.py` + tests
- Agent B: `regime.py` + tests  
- Agent C: `trend_module.py` + `meanrev_module.py`
- Agent D: `funding_filter.py` + `signal_generator.py`

Then: backtester → tune config (sequential).

### Phase 3 (Steps 14–18): Sequential (risk layer is critical path)
`position_sizer.py` → `risk_manager.py` → `exit_manager.py` → `kill_switch.py` → risk test suite.

**Gate:** All risk tests must pass before Phase 4.

### Phase 4 (Steps 19–22): Partial parallel
- Agent A: `order_manager.py` + `position_tracker.py`
- Agent B: `ws_stream.py`
Then wire `main.py` → `integration_test.py`.

### Phase 5 (Steps 24–28): Sequential
Journal → dashboard → alerts → paper_trade_check → paper trade 4 weeks.

### Phase 6 (Steps 29–30): Live
Only after: profit factor > 1.3, max drawdown < 12%, zero liquidations.
Start with 0.5% risk, 5x leverage, 3 positions, majors only.

---

## Prerequisites Note

Binance Futures Testnet API keys (Step 0A) must be created before running `scripts/test_connection.py`. Go to https://testnet.binancefuture.com, log in with GitHub, generate API key + secret, add to `.env`.
