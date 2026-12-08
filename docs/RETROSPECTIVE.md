# Crypto Futures Bot — Project Retrospective

**Date:** 2026-06-08
**Status:** Engineering complete (Phases 1–5). Alpha search concluded — no strategy clears a deployable bar.
**Tests:** 246 passing. **Liquidations across every backtest / walk-forward / paper run: zero.**

---

## 1. Executive summary

We built a complete, well-tested, regime-adaptive Binance USDT-M futures bot and then ran an
exhaustive, honest search for a trading edge. The honest verdict:

> **The engineering succeeded; the alpha did not.** Across eight strategy families, validated with
> purged/walk-forward cross-validation, net of fees, over up to six years of data, **nothing clears a
> deployable bar.** The single closest result — cross-sectional weekly momentum — reached OOS
> profit factor **1.13**, short of the pre-committed **1.2** gate, and is best treated as a marginal
> anomaly that live slippage would likely consume.

This is a *valuable* negative result. We know, rigorously, that the edge is not extractable from
OHLCV + funding data on these 12 symbols — which is worth far more than a curve-fit backtest that
dies with real money. The bot stands as a safe, complete framework awaiting a genuine edge.

---

## 2. What was built (Phases 1–5)

| Phase | Deliverable | Notes |
|-------|-------------|-------|
| **1 — Data** | `binance_client`, `data_manager`, `derivatives_feed`, `mock_binance` | Signed REST, time-sync, retry/backoff; OHLCV parquet cache; funding/OI/basis; a full mock server so everything is testable offline with no keys. |
| **2 — Analysis** | `indicators`, `regime`, `trend_module`, `meanrev_module`, `funding_filter`, `signal_generator`, `backtester` | Regime classifier (TRENDING/RANGING/CHAOTIC); MTF trend + mean-reversion; portfolio backtester with realistic fees/funding/slippage/liquidation. |
| **3 — Risk** | `position_sizer`, `risk_manager`, `exit_manager`, `kill_switch` | Fixed-risk sizing with a **mandatory liquidation-buffer reject**; daily/weekly circuit breakers; correlation guard; trailing/breakeven/partial exits; file-flag kill switch with auto-trip. **This layer is why liquidations are always zero.** |
| **4 — Execution** | `order_manager`, `position_tracker`, `ws_stream`, `main.py` | Signed order placement (entry + protective stop/TP); position polling with liquidation alerting; WebSocket kline/markPrice feed; the live `TradingBot` loop, journal-wired. |
| **5 — Monitoring** | `trade_journal`, `dashboard`, `alerts`, `paper_trade_check` | SQLite journal (signals/trades/daily); live `rich` dashboard; console/Telegram alerts; self-contained paper-trading harness with simulated fills. |

**Research infrastructure** (the real hero of the project):
`walkforward.py` (per-symbol directional), `walkforward_xs.py` (cross-sectional), `diagnose.py`
(cost/timeframe/regime/universe), `tune_trend.py`, plus the ML pipeline (`src/ml/`: `dataset`,
`features`, `purged_cv`, `classifier`) and `train_classifier.py`.

---

## 3. The alpha search — every strategy, with numbers

All figures are **out-of-sample, net of the 0.18 % round-trip fee**, from walk-forward validation.

| # | Strategy | Best OOS result | Verdict |
|---|----------|-----------------|---------|
| 1 | Trend-following, 1h, 8 symbols | PF 0.34 | No edge |
| 2 | Trend-following, **4h, majors, 3yr** | PF **0.99**, exp −0.005R, 3/8 folds | Robustly **breakeven**, regime-dependent |
| 3 | Funding-rate contrarian | 0–1 trades per OOS month | **Untradeable** — funding stayed calm; no extremes to fade |
| 4 | Volatility breakout (squeeze) | gross PF 1.15 → **net 0.98** | **Cost-bound** — real gross edge, smaller than fees |
| 5 | Regime filter: market-wide ADX | PF 0.82 | Hurt — chop had decent ADX too |
| 6 | Regime filter: ATR-expansion | PF 0.96 | Reshuffled, net flat (helps chop / hurts trends) |
| 7 | Regime filter: combined | PF 0.91 | Over-restrictive |
| 8 | **ML entry classifier (XGBoost, 20 feats)** | OOS PF **0.89**, base rate 53.1 %, Brier 0.25 | **Hard stop** — no discrimination; top feature was *day-of-week* (calendar noise) |
| 9 | Cross-sectional momentum, daily/2×-daily | PF 0.83 | Turnover fees sink a ~zero gross signal |
| 10 | Cross-sectional **mean-reversion** | PF 0.80 | No edge (its mirror also loses → gross signal ≈ 0) |
| 11 | **Cross-sectional momentum, weekly, 6yr, robust selection** | **PF 1.13**, +77.9 % / 5yr, 10/18 folds | **Near-miss** — below the 1.2 gate; marginal anomaly |

**Two structural findings emerged from the diagnostics, not guesswork:**

- **Trend quarters and chop quarters want *opposite* filter conditions.** ATR-expansion rescued the
  choppy quarters but killed the trending ones — so no single static market-wide filter can separate
  winners from losers. The breakeven-ness is fundamental.
- **Turnover is the tax that kills cross-sectional momentum.** A real gross edge (PF ~1.5) exists, but
  daily rebalancing pays it all to Binance. Only at **weekly** rebalance does net cross 1.0 — and even
  then it tops out at 1.13.

---

## 4. The one near-miss: cross-sectional weekly momentum

The most edge-like result, and the only strategy with a positive out-of-sample Sharpe.

- **Setup:** each week, rank 12 symbols by momentum (24h–7d lookback), go long the top-k / short the
  bottom-k, dollar-neutral. Validated on 5.7 years (2020-09 → 2026-05), 18 folds, with
  **overfit-resistant selection** (best *median* sub-block Sharpe, not peak).
- **Result:** aggregate OOS **PF 1.13**, +77.9 % net over five years, **10/18 folds positive**,
  median train-vs-OOS PF gap **+0.31** (modest — the robust selection worked).
- **Why we stopped anyway:** the pre-committed gate was PF 1.2. We got 1.13. A market-neutral edge
  this thin would likely not survive real-world slippage beyond the 0.18 % modeled. The eye-catching
  aggregate Sharpe (1.91) is **unreliable** — it concatenates folds of mixed rebalance frequency under
  one annualization factor; trust the PF.

It is a genuine *near*-miss, not a clear failure — the honest place to stop and reassess, exactly as
the spec prescribed.

---

## 5. What made this honest (methodology)

The discipline is the project's real product. Highlights:

- **A real backtester bug, found and fixed.** The first backtester had intrabar lookahead — it
  ratcheted the trailing/breakeven stop using a bar's *high*, then tested that bar's *low* against the
  raised stop, falsely closing winners. Fixing it moved a result from −60 % to −27 % and exposed that
  the trend module did have a (regime-dependent) signal. *Lesson: always have a regression test that
  pins the no-lookahead invariant.*
- **Purged walk-forward + embargo for ML.** Labels depend on the forward price path, so a naive split
  leaks the future. We purge train samples whose label resolves into the test window and embargo a few
  days around the boundary — with an explicit leakage assertion in the tests.
- **Net of fees, always.** The 0.18 % round-trip cost killed the breakout strategy and the daily
  cross-sectional book. Gross numbers are meaningless here.
- **Hard-stop rules, honored.** The ML spec said "if XGBoost can't beat OOS PF 1.1, stop — don't try
  five more variants." We stopped. The cross-sectional gate was 1.2; we got 1.13 and stopped.
- **Calibration, feature importance, train-vs-OOS gap** reported every run as overfit detectors.

---

## 6. Where a real edge might actually live (future work)

The search rules out *directional and cross-sectional TA on OHLCV + funding for these 12 majors*. It
does **not** rule out edges that need different data or structure. In rough order of promise:

1. **Lower-frequency cross-sectional momentum, refined.** The weekly result (PF 1.13) is the warmest
   lead. Worth testing *before* abandoning: monthly rebalance (even lower turnover), a wider universe
   (30–50 symbols — cross-sectional strategies improve with breadth), volatility-targeted weighting,
   and a transaction-cost model with maker rebates (post-only limit orders cut the fee that's eating it).
2. **New data the bot can't currently see.** The most likely home of a real edge:
   - **Historical open interest** (CoinGlass) — OI divergence was on the original feature list but
     Binance only keeps ~30 days. Properly aligned multi-year OI is a genuinely different signal.
   - **Order-book / microstructure** (depth imbalance, queue dynamics) for shorter-horizon edges.
   - **On-chain flows, stablecoin supply, exchange net-flows** — slower, fundamentals-driven signals.
   - **Funding-curve term structure / basis** across expiries.
3. **Market-making / liquidity provision** rather than directional prediction — a structurally
   different business that monetizes spread + rebates, where the risk engine we built is directly useful.
4. **Event/regime overlays** (macro releases, funding settlement timing) as *filters* on a base edge,
   not as the edge themselves.

**What is *not* worth doing:** more directional-TA variants or more ML feature sets on this same data.
The walk-forward has answered that question three times over.

---

## 7. Current state & how to resume

- **Codebase:** Phases 1–5 complete, 246 tests green, config-gated experimental modules default-off.
- **Data cached:** `data_cache/long` (3yr), `data_cache/ml` (3yr full-column incl. taker volume),
  `data_cache/vision` (5.7yr from data.binance.vision).
- **Run the bot (paper/testnet):** `python main.py` (needs testnet keys in `.env`) or
  `python scripts/paper_trade_check.py --mock` for an offline dry run.
- **Re-open the search:** `scripts/walkforward.py` (directional), `scripts/walkforward_xs.py`
  (cross-sectional, supports `--invert`, `--cache-dir`), `scripts/diagnose.py`,
  `scripts/train_classifier.py`. All enforce the same honest gates.
- **The kill switch and risk layer are production-grade** — zero liquidations is not luck, it's the
  liquidation-buffer reject in `position_sizer` plus the circuit breakers in `risk_manager`.

**Bottom line:** a safe, honest, well-engineered framework with a proven validation discipline,
parked until a real edge — most likely from new data — is found and made to clear the bar.

---

## Addendum — Final close-out (2026-06-08)

After the main retrospective, one more hypothesis was probed and rejected, and the project is now
formally closed.

### OI + order-flow microstructure (Phase A probe)

We pulled 3 years of **historical open interest, account/top-trader long-short ratios, and taker
buy/sell flow** for all 12 symbols from Binance's public `metrics` archive (data.binance.vision —
same provider, no API key; substituted for CoinGlass, which needs a key and gives cross-exchange
aggregates we don't need to predict Binance contracts). We ran a **cheap Information Coefficient
probe before building anything**: does any feature predict 4h / 8h / 24h forward returns?

**Result: no.** Every candidate — OI change, OI/price divergence, long-short positioning (level and
change), top-trader ratios, taker imbalance, CVD — produced pooled **|IC| ≤ 0.017**, at most half the
0.03 tradeable floor, at every horizon. A faint, fold-consistent OI-change signal exists (IC −0.017)
but is economically meaningless: fees alone dwarf it. By the time positioning shows up in OI or CVD,
it is already in price. The hard gate fired; **Phase B was never built.** (The IC framework is
audited and recovers a known 0.83 IC on synthetic data — the null result is real, not a blind probe.)

### The complete falsified list — nine categories

| # | Category | Best honest OOS result |
|---|----------|------------------------|
| 1 | Trend-following, 1h | PF 0.34 |
| 2 | Trend-following, 4h / majors | PF 0.99 (breakeven, regime-dependent) |
| 3 | Funding-rate contrarian | Untradeable (no funding extremes) |
| 4 | Volatility breakout | Net PF 0.98 (cost-bound) |
| 5 | Market-wide regime filters (ADX / ATR) | PF 0.82–0.96 |
| 6 | ML entry classifier (XGBoost, 20 feats) | PF 0.89, no discrimination |
| 7 | Cross-sectional momentum (incl. weekly) | **PF 1.13** — the near-miss, below the 1.2 gate |
| 8 | Cross-sectional mean-reversion | PF 0.80 |
| 9 | OI + order-flow microstructure | max \|IC\| 0.017 (< 0.03 gate) |

### The honest conclusion

> **There is no retail-accessible edge in Binance OHLCV + funding + positioning data for these
> majors.** Across nine independent strategy families, validated with purged/walk-forward
> cross-validation, net of fees, over up to six years of data, nothing clears a deployable bar. This
> is not a tuning failure — it is what an efficient, heavily-arbitraged market looks like from the
> outside with public, low-frequency data.

### What would genuinely change the answer

Not more strategies on this data. A different *input* or *game*:

- **Institutional / non-public data** — L2 order-book depth and queue dynamics, tick-level trades,
  liquidation feeds, cross-exchange aggregated OI, on-chain and exchange net-flows. These contain
  information not yet in the 5-minute public summaries.
- **HFT / co-location infrastructure** — sub-second horizons where microstructure edges live, gated
  by latency and rebate tiers, not by model cleverness.
- **Fundamentally different markets or roles** — illiquid long-tail alts (less arbitraged), or
  *market-making* (monetize spread + rebates) rather than directional prediction. The risk engine
  built here is directly reusable for the latter.

**All three are out of scope for this setup** (retail API, public data, no co-location). Pursuing them
means a different project with different infrastructure — not another variant in this one.

### Final state

The bot is **parked, not abandoned.** Phases 1–5 are complete, 286 tests pass, and **zero
liquidations occurred in any run** — the risk engine is production-grade. The validation harness
(`walkforward.py`, `walkforward_xs.py`, `train_classifier.py`, `probe_ic.py`, `diagnose.py`) is ready
to judge any future hypothesis against the same honest gates: add a feature or a strategy, point it at
data, read the verdict. The discipline that produced nine clean negatives is the asset that will
recognize a real edge if one ever appears.

**Project complete.**

---

## Addendum 2 — On-chain probe (2026-06-08)

A tenth category was probed after the close-out, under the same Phase-A IC discipline.

**Data availability (the gating reality).** Only **DefiLlama** offers free, deep history (stablecoin
supply and chain TVL, 5–8 years daily, no key). **CoinGecko** historical is now key-gated (HTTP 401);
**CryptoQuant** requires a token and paywalls the marquee features — **exchange net-flow, reserves,
and whale transfers are NOT freely obtainable** with usable history. So the free probe could only test
**stablecoin-supply change** and **TVL change** for BTC/ETH/SOL at daily horizons (1d/3d/7d).

**Result — a marginal pass that failed robustness.** 7-day stablecoin-supply growth nominally cleared
the |IC| > 0.03 gate (IC ≈ 0.04, growing with horizon, economically sensible: mints = buying power).
But a **lag-sensitivity check sank it**: shifting the feature one day (removing any same-day
alignment overlap) halved the IC and collapsed fold-stability below the gate. A genuinely predictive
signal survives a one-day lag; this one did not. **Honest verdict: no robust on-chain predictive edge
in the free subset** — the nominal pass was a near-contemporaneous co-movement, not forecasting.

**Scope caveat:** the strongest on-chain features (exchange flows, whale transfers) remain **untested**
because they are paywalled. This null result falsifies only the free stablecoin-supply + TVL
hypothesis, not on-chain signal in general. Probing the paid features would require an API key and is
out of scope for this free-tier setup.

The framework remains parked; `scripts/fetch_onchain.py` and `scripts/probe_onchain_ic.py` are reusable
for any future on-chain hypothesis (free or keyed).

---

## Addendum 3 — Cross-sectional momentum: edge confirmed, not deployable (2026-06-09)

The weekly cross-sectional momentum near-miss (PF 1.13) was revisited with four levers
(turnover, maker fees, breadth, weighting) on the 5.7yr / now-40-symbol vision panel, then a
funding model and volatility-targeting. Honest discipline throughout: overfit-resistant selection
(best median sub-block), net of fees, purged walk-forward.

**What worked — a genuine, non-overfit edge.** Breadth was the decisive lever: expanding 12→40
symbols lifted OOS PF 0.78→1.41 with a near-zero train-OOS gap (0.02), positive in 16/21 folds across
**every regime** (bull 2021, bear 2022, recent 2025-26 — not a single-season artifact). Adding 8h
perp funding *helped* (PF 1.41→1.43; a market-neutral book net-collects carry). The edge **survives
risk control** — applying 20-30% vol-targeting keeps PF ~1.32-1.37, proving it's real alpha, not
unlevered volatility exposure. This is the only genuine trading edge the entire project produced.

**Why it's still not deployable.** It is a **low-Sharpe (~0.6) edge**:
- Max drawdown 65% raw; vol-targeting at 20% cut it to ~40% — but **never below the 25% bar**.
- Sharpe ~0.6 — **below the 0.8 bar**; vol-targeting didn't improve it (scaling moves return and risk
  together; the bad regimes weren't disproportionately high-vol).
- The recent (2025-26) edge is marginal (PF ~1.1).

You cannot risk-control a 0.6-Sharpe strategy down to a 25%-drawdown profile without a Sharpe it does
not have. A 65%-(or even 40%-)drawdown strategy also collides head-on with the bot's 12% kill switch.

**Verdict: confirmed-but-not-deployable.** A real, honest, regime-robust market-neutral edge exists in
breadth-driven cross-sectional momentum — but its risk-adjusted quality is below a prudent deployment
bar, and below what this bot's risk layer would tolerate. Parked as the project's one validated edge,
awaiting either a higher-Sharpe refinement (better entry timing, a chop filter that lifts the mid-2024
trough) or acceptance of a lower bar with much-reduced size. The harness (`xs_levers.py`,
`xs_deploy.py`, funding + vol-targeting in `cross_sectional.py`) is reusable for any such follow-up.

## Addendum 4 — Regime/timing filters to lift the XS Sharpe (2026-06-09)

Follow-up to Addendum 3: can causal regime filters lift the breadth XS momentum edge from ~0.6
toward the ~1.0 Sharpe / <25% DD deployment bar? Four filters tested as exposure overlays, each a
**causal** per-bar signal (trailing percentile via `shift(1)` → strictly past data), thresholds fixed
**a-priori** (NOT tuned to the known mid-2024 trough), validated OOS across all 21 purged-walk-forward
folds with robust (median sub-block) config selection, funding-inclusive.

**Walk-forward results (40-symbol vision panel, funding on):**

| filter | OOS PF | Sharpe | maxDD | +folds | 25-26 PF | train-OOS gap |
|---|---|---|---|---|---|---|
| baseline (no filter) | 1.43 | **0.78** | 47.5% | 16/21 | 1.72 | −0.19 |
| 1. dispersion sit-out | 1.67 | **0.82** | 44.0% | 14/21 | 1.77 | −0.09 |
| 2. trend-strength gate | 1.44 | 0.64 | 39.9% | 14/21 | 0.91 | +0.33 |
| 3. momentum-quality | 1.24 | 0.46 | 56.7% | 12/21 | 1.14 | +0.14 |
| 4. vol-regime sit-out | 1.20 | 0.32 | 53.7% | 15/21 | 1.48 | −0.07 |
| 1+3 dispersion+momqual | 1.65 | 0.82 | 39.9% | 15/21 | 1.75 | +0.07 |

**What worked.** Only the **cross-sectional dispersion filter** — the theoretically-correct one
(momentum needs return dispersion across names to work) — helped: Sharpe 0.78→0.82, PF 1.43→1.67,
a *negative* train-OOS gap (−0.09, i.e. OOS better than train → no overfit), and 2025-26 *strengthened*
(1.72→1.77). It helps a majority of folds and is not a 2024-only artifact. The other three filters all
hurt Sharpe and/or overfit (trend-strength inverted 2025-26 to PF 0.91 with a +0.33 gap).

Note the walk-forward baseline Sharpe is **0.78**, higher than Addendum 3's 0.60 full-sample
fixed-config number — robust per-fold config selection is itself worth ~0.18 Sharpe.

**Why still not deployable.** The dispersion filter clears Sharpe>0.8, PF>1.2, 25-26-intact, majority
folds, gap<0.15 — but **maxDD stays ~40-44%**, far from the <25% gate. Stacking the winning dispersion
filter with vol-targeting (the standard DD remedy) was tested on clean continuous state:

| disp + risk overlay (continuous, 7d/k3, funding) | PF | Sharpe | maxDD |
|---|---|---|---|
| dispersion only | 1.54 | 0.73 | 66.2% |
| dispersion + voltgt 15% | 1.38 | 0.50 | 46.8% |
| dispersion + voltgt 20% | 1.40 | 0.51 | 56.2% |

Vol-targeting **hurt** Sharpe (0.73→0.50) without cracking DD<25% — confirming Addendum 3 with clean
state (no per-fold warmup confound). The drawdowns are clustered momentum crashes; trailing-realized-vol
scaling reacts too slowly to clip them and bleeds Sharpe in calm periods.

**Verdict: parked, honestly.** The dispersion filter is a genuine, non-overfit *improvement* (Sharpe
0.78→0.82, PF→1.67) and is the right overlay if this edge is ever revived. But Sharpe only marginally
clears 0.8 (not the ~1.0 ideal) and **no honest configuration brings maxDD under 25%** — the DD gate is
uncrackable by the principled mechanisms (dispersion + vol-targeting). Per the anti-overfit discipline,
stopped here rather than chasing more filters/params to force the DD gate. The edge remains the
project's one validated alpha; it is confirmed-but-not-deployable under a prudent risk bar.
Harness: `scripts/xs_filters.py`; backtester overlays (`confirm_lookback`, `regime_scale`) in
`src/analysis/cross_sectional.py` are config-gated and default-off (290 tests green).

## Addendum 5 — Per-leg stop CRACKS the DD gate: edge is deployable-grade (2026-06-09)

Addendum 4 left one hypothesis: the drawdowns are *clustered momentum crashes that
trailing-vol scaling reacts to too slowly* — so test mechanisms that react FAST to realized losses.
Four were tested on the dispersion-filter baseline (PF 1.67 / Sharpe 0.82 / DD 44%), each requiring
**path-aware bar-by-bar period simulation** (the production backtester only computes a single
period-end jump, so it physically cannot see an intra-week crash). A standalone harness
(`scripts/xs_dd.py`) reimplements the backtester's exact selection/cost/funding — **validated to
reproduce it to 1e-16** with mechanisms off — and adds the intra-period path. Same discipline:
causal, funding-inclusive, purged walk-forward, a-priori thresholds, all 21 folds.

| mechanism | PF | Sharpe | maxDD | +folds | 25-26 PF | gap |
|---|---|---|---|---|---|---|
| dispersion baseline | 1.67 | 0.82 | 44.0% | 14/21 | 1.77 | −0.09 |
| **per-leg stop −20%** | **2.23** | **1.41** | **21.8%** | **16/21** | **1.88** | **−0.32** |
| per-leg stop −15% | 1.99 | 1.28 | 25.8% | 16/21 | 2.35 | +0.05 |
| per-leg stop −25% | 2.20 | 1.26 | 26.1% | 15/21 | 1.74 | −0.12 |
| book-DD breaker −15%/50% | 1.63 | 0.85 | 33.3% | 15/21 | 1.77 | −0.16 |
| book-DD breaker −20%/50% | 1.57 | 0.79 | 33.3% | 14/21 | 1.77 | −0.33 |
| reversal exit (1d) | 0.67 | −0.65 | 56.2% | 5/21 | 0.92 | +0.19 |
| reversal exit (2d) | 0.94 | −0.09 | 43.9% | 9/21 | 1.20 | +0.23 |
| lower-k (5/8/10) | 1.23 | 0.38 | 27.7% | 13/21 | 1.47 | +0.23 |

**The per-leg hard stop is the answer — exactly the predicted mechanism.** Momentum crashes are
violent single-name reversals (losers squeezing up against the short leg); a hard per-name stop clips
that specific left tail intra-week, where book-level vol-targeting reacts a week+ too late. The
**−20% stop clears ALL SIX hard gates**: maxDD 21.8% (<25%), Sharpe **1.41** (>0.8, past the ~1.0
ideal), PF 2.23 (>1.2), 2025-26 PF 1.88 (intact, strong), 16/21 folds (76% majority), gap −0.32
(OOS PF *exceeds* train → no overfit). Robust across the whole a-priori neighborhood: −15/−20/−25 all
pass Sharpe>1.2 and PF≈2.0; −20 is the sweet spot, not a knife-edge. Per-fold: it rescues *every*
deep-DD fold across 2022/2023/2024/2026 (e.g. 2024-10 PF 0.70→2.99, 2023-10 0.60→4.28) — a general
tail-clip, not a 2024-trough fit. The other mechanisms fail: book-DD breaker helps DD only modestly
(too coarse), reversal-exit destroys the edge (momentum must ride through noise; only the *tail*
should be cut), lower-k dilutes the alpha.

**Verdict: DEPLOYABLE-GRADE — the project's first.** Breadth XS momentum + dispersion filter + per-leg
−20% stop is a real, regime-robust, non-overfit, funding-inclusive, net-of-fees market-neutral edge
clearing a prudent risk bar (Sharpe 1.4, DD 22%, PF 2.2).

**Honest caveats before live capital:**
1. **Stop-fill optimism** — the sim realizes exactly at −20%; real stops slip in violent moves. The
   −25% variant (a proxy for worse fills) still passes (Sharpe 1.26, DD 26%), so there is buffer, but
   expect live Sharpe ~1.1–1.3, not 1.41.
2. **Requires intra-week stop execution** (Phase 4 order management) — positions must be monitored
   *between* weekly rebalances and stop orders fired. Not yet wired for the XS strategy.
3. **22% DD collides with the bot's 12% kill switch.** This dollar-neutral sleeve has a fundamentally
   different risk profile than the directional bot and needs its OWN risk envelope, or to run at ~half
   size (DD ~11%).
4. Deploy the robust −20% but expect the −15/−25 *envelope* of outcomes, not the point estimate.

**Recommended next step: Phase 5 paper-forward** to validate stop fills and intra-week execution in
real-time before any live capital (the Phase 6 live gate requires forward validation regardless).
Harness: `scripts/xs_dd.py` (path-aware). Analysis only — nothing wired; production backtester
untouched, 290 tests green.

## Addendum 6 — Survivorship bias CORRECTS the deployable verdict (2026-06-09)

Before risking the Addendum-5 "deployable-grade" claim (Sharpe 1.41 / DD 21.8% / PF 2.23) on
capital, three honesty checks were run. One of them overturns the verdict.

**Cost robustness — PASSES.** Re-ran the deployable config (dispersion + per-leg −20% stop) on the
40-symbol universe at 1×/1.5×/2× transaction costs (`scripts/xs_coststress.py`):

| cost one-way | PF | Sharpe | maxDD |
|---|---|---|---|
| 0.090% (1×) | 2.23 | 1.41 | 21.8% |
| 0.135% (1.5×) | 2.06 | 1.31 | 24.5% |
| 0.180% (2×) | 1.98 | 1.25 | 24.8% |

Even at 2× costs all gates hold (Sharpe 1.25, PF 1.98, DD 24.8%), gap stays negative. The edge is
not a fee-mirage. **But this was measured on the biased universe.**

**Survivorship bias — FAILS, and this is decisive.** The backtest universe was 40 symbols liquid
*today* — a forward-looking, survivorship-biased selection. data.binance.vision lists **751 USDT-M
perps that ever traded**; the 40 are the survivors. Re-ran the SAME walk-forward (dispersion +
−20% stop, robust selection, 21 folds) on a 194-symbol universe = 40 survivors + a random,
performance-unbiased sample of the other ~711 (incl. delisted/dead coins). Both no-funding for an
apples-to-apples comparison (`scripts/xs_survivorship.py`, `scripts/fetch_vision_full.py`):

| universe | PF | Sharpe | maxDD | train-OOS gap |
|---|---|---|---|---|
| original 40 (no funding) | 2.03 | **1.27** | 28.4% | −0.28 (clean) |
| expanded 194 (survivorship-free) | 1.27 | **0.50** | 41.6% | **+0.41 (overfit)** |

Sharpe collapses 1.27 → 0.50, DD blows out to 42%, and the gap flips from −0.28 (OOS beat train) to
+0.41 (train >> OOS = overfit). **A large part of the headline Sharpe was hindsight.**

**Liquidity filter does NOT rescue it.** A fair objection: top/bottom-3 of 194 picks untradeable
extremes (pumping low-caps, dying coins). So a causal point-in-time liquidity filter was added —
include the full universe but only rank names in the top-N by trailing dollar volume (shift(1), no
lookahead; `scripts/xs_liquidity.py`):

| liquidity filter | PF | Sharpe | maxDD | gap | 25-26 PF |
|---|---|---|---|---|---|
| top-30 by $vol | 1.42 | **0.71** | 40.1% | +0.20 | 1.05 |
| top-50 by $vol | 1.35 | 0.58 | 62.8% | +0.55 | 2.93 |
| top-75 by $vol | 1.25 | 0.46 | 47.6% | +0.31 | 1.13 |

Best honest configuration (top-30 liquid) is **Sharpe 0.71, DD 40%, gap +0.20, weak 2025-26 (PF
1.05)** — below the 0.8 deployment bar, with mild overfit and an uncapped drawdown. Even crediting the
~+0.1–0.15 Sharpe that funding adds, it fails the DD gate badly and carries a positive overfit gap.

**Corrected verdict: NOT deployable. Addendum 5 is superseded.** On an honest, survivorship-free,
causally liquidity-filtered universe the edge is **~0.7 Sharpe with ~40% drawdown** — essentially the
~0.6 Sharpe we saw before the stop/filter work, not the 1.4 the curated 40-symbol universe implied.
The per-leg −20% stop and the dispersion filter are mechanistically sound and *do* help, but they were
amplifying a survivorship-inflated baseline. The 40 hand-picked survivors flattered the result; you do
not know in advance which liquid coins will survive, and the point-in-time universe includes the
boom-bust names the curated set quietly excluded.

This is the project's honest bottom line: **a real but weak (~0.6–0.7 Sharpe), high-drawdown
market-neutral momentum tendency — confirmed-but-not-deployable at a prudent bar.** Lesson recorded:
*always validate on a point-in-time, survivorship-free universe before trusting a backtest Sharpe.*
The 40-symbol cost-stress and walk-forward were rigorous in every respect except the one that mattered
most — the universe itself was the overfit. Artifacts: `scripts/{fetch_vision_full,xs_survivorship,
xs_liquidity,xs_coststress}.py`; data `data_cache/vision_full/` (194 symbols).

## Addendum 7 — Trader-style setup refinements: all rejected, baseline wins (2026-06-09)

Tested whether trader-style entry-timing / exit refinements layered ON TOP of the XS baseline
(dispersion + per-leg −20% stop) improve it. Path-aware walk-forward, funding+fees, robust selection,
21 folds, 40-symbol panel (`scripts/xs_setups.py`; baseline reproduces the 1.41/2.23 result, validating
the harness). 1h klines fetched for the MTF layer.

| layer | PF | Sharpe | maxDD | gap | 25-26 PF |
|---|---|---|---|---|---|
| baseline (disp + −20% stop) | 2.23 | **1.42** | 21.6% | −0.38 | 1.88 |
| 1. pullback entry (EMA6, 6b) | 2.08 | 1.10 | 19.1% | −0.92 | 1.52 |
| 2. volume confirmation | 1.72 | 1.09 | 20.6% | −0.13 | 2.73 |
| 3. MTF 1h-trend alignment | 2.14 | 1.28 | 28.7% | +0.08 | 2.05 |
| 4. partial TP +1R / 40% | 1.73 | 1.09 | 27.2% | −0.61 | 1.70 |
| 4. partial TP +2R / 50% | 1.94 | 1.32 | 21.4% | −0.63 | 1.76 |
| 5. trailing stop +1R / 10% | 1.90 | 1.29 | 21.4% | −0.12 | 1.73 |

**Every refinement cut Sharpe (1.42 → 1.10–1.32). None kept.** The two that lowered DD (pullback 19.1%,
volume 20.6%) sacrificed far more Sharpe than sizing down would — dominated. No best-combo was run:
stacking layers that each reduce Sharpe only compounds the loss (fishing for a passing combo = overfit).

**Why:** momentum's edge is the RIGHT tail (a few legs that run). Pullback/volume/MTF reduce breadth and
miss entries; partial-TP and trailing cap the winners. They all clip the right tail. The −20% hard stop
helps precisely because it clips the LEFT tail (crashes) and leaves winners alone — these layers do the
opposite of what momentum needs. **The simple baseline (rank, hold weekly, −20% stop) is the best
configuration.** (Note: all on the survivorship-biased 40-panel; the honest universe is still ~0.7
Sharpe per Addendum 6 — this only establishes that the trader layers don't help relatively.)

## Addendum 8 — Point-in-time survivorship test CORRECTS Addendum 6: edge largely holds (2026-06-09)

Addendum 6 concluded the edge "collapsed to ~0.5–0.7 Sharpe (survivorship bias)". **That conclusion
was a methodology artifact and is hereby corrected.** It used a random 194-symbol subset; ranking
"top-N liquid" within a random 26%-subset corrupts the liquidity signal (the subset's top-50 is mostly
noise, not the genuinely liquid coins), producing an overfit, deflated result.

**Rigorous redo (`scripts/xs_pit.py`):** fetched the FULL universe — **732 of the ~751 USDT-M perps
that ever traded** (incl. delisted/dead) — and funding for the 622-symbol traded shortlist. Tradeable
universe reconstructed AS OF each rebalance: LISTED (enough non-NaN price history for the lookback;
delisted symbols drop out via NaN — enforced causally by the valid mask) and LIQUID (top-N by TRAILING
dollar volume, shift(1) → no look-ahead). No symbol included for surviving to today. Full purged
walk-forward, robust selection, net fees + funding.

**Funding-inclusive (apples-to-apples with the funding-inclusive 1.41 / 2.23 / 21.6% biased baseline):**

| point-in-time universe | PF | Sharpe | maxDD | gap | 25-26 PF |
|---|---|---|---|---|---|
| top-40 liquid | 2.61 | 1.21 | 33.6% | −0.40 | 9.53 ⚠ |
| **top-50 liquid** | 2.00 | **1.29** | 32.9% | +0.12 | 2.00 |
| top-60 liquid | 1.88 | 1.08 | 28.3% | +0.50 ⚠ | 2.29 |

No-funding (conservative): top-50 Sharpe 1.12 / gap +0.05; neighbors 0.64–0.93 with +0.33…+0.55 gaps.

**Verdict: the edge is REAL, not primarily survivorship bias.** On the honest point-in-time
universe it degrades only MODESTLY — funding-inclusive Sharpe ~1.2–1.3 at top-40/50 (vs 1.41 biased),
PF ~2.0, 25-26 intact. It clears the stated gate (Sharpe>0.7, PF>1.3, 25-26 intact). This REVISES the
prior "not deployable / survivorship" call.

**But three real caveats keep it at "tiny size only", not full deployment:**
1. **Cutoff-sensitivity.** Sharpe swings with the liquidity-cutoff N (no-funding 0.64–1.12; funding
   1.08–1.29) and the train-OOS gap is positive (overfit) for several cutoffs (top-60 +0.50, no-funding
   top-40 +0.55). top-50 is the cleanest but is closer to a favorable draw than a broad plateau.
   Expect the LOWER end of the range live (~1.0), not 1.3.
2. **Funding-harvest realism.** Funding adds a lot (it flipped top-40's gap from +0.55 to −0.40, and
   top-40 25-26 PF 9.53 is implausible) — the gains concentrate in SHORTING high-funding low-caps.
   Real-world short-borrow vanishes on dying coins, funding spikes violently, and delisting forces
   covers. The short-leg funding P&L is likely OPTIMISTIC; live will be lower.
3. **Drawdown ~30%.** Well above the bot's 12% kill switch — only viable at small size (¼ size → ~8% DD).

**Net:** a real, modest (~1.0–1.2 realistic Sharpe), funding-and-liquidity-dependent market-neutral
momentum edge that survives honest survivorship-free testing — eligible for TINY live size with eyes
open, NOT full deployment. The running paper-forward is now MORE justified: it tests exactly the
execution + short-borrow + funding realism the backtest cannot. Lesson (corrected): survivorship tests
must use the FULL universe — a random subset corrupts point-in-time liquidity ranking and can falsely
condemn a real edge. Artifacts: `scripts/{fetch_vision_full,fetch_funding_full,xs_pit,xs_liquidity}.py`,
`data_cache/vision_full/` (732 price + 622 funding).

---

# FINAL STATE — Deployment Decision Record (2026-06-09)

This is the authoritative current status of the project. It supersedes earlier per-addendum verdicts
where they conflict. No strategy changes pending; the paper-forward run is the gating next step.

## The edge (confirmed)
Breadth cross-sectional momentum (rank a liquid universe weekly; long top-k / short bottom-k,
dollar-neutral) + causal dispersion filter + per-leg −20% hard stop. **Validated as REAL** on a
point-in-time, survivorship-free universe (732 of ~751 ever-listed USDT-M perps; tradeable set
reconstructed as-of-date by listing + trailing-volume liquidity; full purged walk-forward, net
fees + funding). It is **not** survivorship bias — that earlier scare was a subset-methodology
artifact, corrected in Addendum 8.

## Conservative planning case (what we actually plan against)
- **Sharpe ≈ 1.0** — NOT the 1.3 best-cutoff or the 1.41 biased number. The honest range is
  ~1.0–1.3 depending on the liquidity cutoff; we plan against the LOW end because the result is
  cutoff-sensitive and several cutoffs show an overfit (positive) train-OOS gap.
- **maxDD ≈ 30%** (walk-forward, full size). At **quarter size → ≈ 8% DD**, which fits inside the
  bot's 12% kill-switch margin. Quarter size is the planning size.
- **Profit factor ≈ 2.0**, market-neutral (sheds beta).

## The biggest live unknown — the short leg
The honest backtest's returns lean materially on the SHORT leg harvesting high funding on overheated
low-caps. This is the single largest risk that a backtest CANNOT validate:
- Does short-borrow actually exist on these names, or does it vanish exactly when you want it?
- Does the short leg fill at a tradeable price, or gap away?
- Does the funding actually get harvested, or spike/flip violently and force a cover?
- Do delistings force covers at bad prices?
Until these are answered with live data, the short-leg P&L is assumed OPTIMISTIC.

## Deployment gate (hard, not yet met)
Deploy at QUARTER SIZE only after the running paper-forward (`scripts/xs_paper_trade.py`,
read-only, no capital) confirms short-leg execution realism over a meaningful sample:
1. Short legs actually fill near the intended price (track assumed vs realized — already instrumented).
2. Short-borrow exists on the high-funding low-caps the ranker selects.
3. Funding is harvested roughly as modeled (realized funding vs assumed).
4. The −20% stops fill near −20% (the original execution question; instrumented in `stops.jsonl`).
Realized forward Sharpe should track the ~1.0 planning case, not collapse.

## Status
- **No real capital committed. Not approved for live.**
- Paper-forward RUNNING (read-only public data, simulated fills, own 12% kill switch, checkpointed).
  Currently SIT OUT (market dispersion low → flat, correctly). Data accrues only when dispersion
  opens a book and legs move — could be days/weeks. That wait is expected and fine.
- Directional strategy (Phase 2–4): PARKED (breakeven trend, mean-rev disabled).
- 308 tests passing. Decision to revisit when the paper-forward has accumulated real book/stop/funding data.

## Addendum 9 — Historical realism compression: the −20% stop boost was an execution artifact (2026-06-09)

Instead of waiting weeks for the live paper-forward, both live-realism unknowns were applied to EVERY
historical leg of the deployable config (point-in-time top-50-liquid, funding-incl; `scripts/xs_realism.py`,
using full OHLC for intrabar stop fills).

**ADJ-1 short-borrow / funding-harvest:** of 625 short legs, 47 (8%) flagged unfillable — ALL via
extreme funding (none delisted/illiquid, since top-50-liquid by construction). **+506% of the NET
short-leg funding P&L came from those unfillable legs** (the fillable shorts' funding was net negative).
The funding tailwind is almost entirely on shorts you likely cannot borrow.

**ADJ-2 stop-fill — the dominant effect.** OOS under each stop execution (top-50, funding-incl):

| stop execution | PF | Sharpe | maxDD |
|---|---|---|---|
| clean: close-trigger + fill exactly −20% (the OLD 1.29 number's assumption) | 1.26 | 0.47* | 44% |
| resting stop-market: intrabar trigger + gap-at-open (REALISTIC) | 1.26 | 0.47 | 44% |
| close-detect + market @ next candle (REALISTIC, slower) | 1.39 | 0.66 | 57% |
| realistic fills + drop unfillable shorts (LIVE ESTIMATE) | 1.18 | 0.34 | 50% |
| next-candle fills + drop unfillable shorts | 1.36 | 0.59 | 57% |

(*the "clean" row here triggers INTRABAR; it is NOT the 1.29 — see below.)

**The −20% stop's Sharpe boost (≈0.6 → 1.4, Addendum 5) was an execution artifact.** That 1.29/1.41
required a CLOSE-based trigger (only exit if the 4h bar *closes* below −20%, avoiding intrabar whipsaw)
AND a fill at exactly −20% — an impossible hybrid: if you only act at the close you fill at the close
(already past −20%), not at −20%. Every *consistent* execution is far worse:
- **Resting stop order** → triggers intrabar on any −20% wick → whipsawed out of legs that recover →
  Sharpe **0.47**.
- **Close-check + market order** → no whipsaw but fills at close/next candle (−20% to −30%) →
  Sharpe **0.66**.

**Honest live estimate: Sharpe ≈ 0.4–0.6, maxDD ≈ 45–57%, PF ≈ 1.2–1.4.** This is essentially the
~0.6-Sharpe of the ORIGINAL pre-stop momentum book (Addendum 3) — the stop never really added the
alpha it appeared to. **NOT deployable at any prudent size** (≈50% DD ⇒ even quarter size ≈ 12–14% DD,
at/above the 12% kill switch, for a sub-0.7 Sharpe).

---

# FINAL STATE UPDATE (2026-06-09, post-realism) — supersedes the planning case above

The historical realism compression (Addendum 9) answers the deployment question without waiting for
the live forward run, and it is decisive:

**The edge is REAL but NOT DEPLOYABLE.** It exists (survives point-in-time / survivorship-free testing,
Addendum 8) but its true, execution-honest quality is **Sharpe ≈ 0.4–0.6 with ≈50% drawdown** — not the
1.0–1.3 planning case, and far from the 1.41 headline. Two optimistic assumptions inflated it:
1. **Stop fills** — the −20% stop's apparent boost to ~1.4 required an impossible close-trigger +
   exact-(−20%)-fill hybrid. Realistic execution (resting stop ⇒ intrabar whipsaw, or close-check ⇒
   slippage) halves it to ~0.5.
2. **Funding harvest** — the net short-leg funding depends almost entirely (+506%) on extreme-funding
   shorts that are very likely unborrowable.

**Decision: do NOT deploy. No real capital.** A ~0.5-Sharpe / ~50%-DD strategy does not clear a prudent
bar and collides with the 12% kill switch even at quarter size. This is the same ~0.6-Sharpe book we
found at the very start (Addendum 3) — the dispersion filter and stop dressed it up, but execution
honesty strips that back off.

**Status going forward:**
- XS strategy: PARKED as confirmed-real-but-not-deployable. Would need a genuinely different
  risk/exit mechanism (the −20% stop is not it) to become viable — a future research effort, not a tweak.
- Directional strategy: PARKED (breakeven).
- Paper-forward bot: may keep running as cheap ground-truth on stop fills, but the deployment question
  is already answered NO — it is no longer gating anything.
- Project posture: **no live trading.** The honest, hard-won conclusion of the whole effort is that no
  configuration found clears a prudent deployment bar once survivorship and execution are modeled
  honestly. That is a successful risk outcome — the discipline prevented deploying a mirage.

## Addendum 10 — Delta-neutral funding-harvest probe (STEP 0+1) (2026-06-09)

New direction: structural carry (short perp + long spot to collect positive funding), NOT prediction.
Key structural advantage over the failed momentum short: positive-funding harvest needs NO borrow
(perp short = margin; spot long = cash), so the borrow constraint that killed the momentum short
does not apply. `scripts/funding_harvest.py`.

**STEP 0 data:** funding confirmed (622 symbols, 2019-2026). NO free historical liquidation dumps on
data.binance.vision (only aggTrades/klines/metrics/markPrice/indexPrice/premiumIndex) — forceOrders is
realtime-only → proceed funding-only, add liquidation timing later. Spot + indexPrice klines ARE
available (hedge/basis measurable later).

**STEP 1 funding harvest (funding-only, basis not yet included), top-N liquid (=hedgeable), +funding:**

| config | gross/yr | net/yr | Sharpe | +wks | turn |
|---|---|---|---|---|---|
| top-5 (no fees) | 22.7% | 22.7% | 3.08 | 89% | 1.31 |
| top-5 (taker) | 22.7% | 10.7% | 1.44 | 54% | 1.31 |
| top-10 (taker) | 20.1% | 9.6% | 1.58 | 51% | 1.16 |
| top-20 (taker) | 18.6% | 10.5% | 2.11 | 61% | 0.88 |
| top-10 (maker, half-fee) | 20.1% | 14.9% | 2.46 | 78% | 1.16 |

Funding persistence IC (trailing-wk vs next-wk) = **+0.743** → the carry is highly predictable.

**But per-year (top-10 taker) shows strong regime-dependence + secular decay:**
2020 +24.9% / 2021 +43.8% / 2022 −6.9% / 2023 +0.3% / 2024 +12.9% / 2025 −6.8% / 2026 −17.9%.
Gross funding compressed 54.9% (2021) → 4.4% (2025) → −5.8% (2026) as the trade got arbitraged.
The full-sample +10%/yr is carried by 2020/2021/2024 contango bulls; the **recent ~1.5yr is net
NEGATIVE** (gross funding now below the ~10%/yr fee drag at this turnover).

**GATE verdict:** PASSIVE harvest is NOT "reliably positive" — it's a real, large, predictable
contango carry in bull regimes but bleeds in bear/calm and has decayed to net-negative in 2025-26.
Caveats unmeasured: basis/tracking risk (funding-only here; needs index/spot → would lower Sharpe).
Concentration OK (383 distinct names; liquid majors LINK/EOS/LTC/FIL/BTC/ETH/DOGE most frequent).

**Implication:** the regime-dependence is EXACTLY what STEP 2 (liquidation-cascade / funding-spike
timing) is meant to fix — harvest opportunistically after spikes, not year-round. STEP 2 is well
motivated but must clear a high bar: turn the recent (2025-26) period net-positive after fees AND
basis. Liquidation history being unavailable, STEP 2 would use funding-spike-as-cascade-proxy.
Reported for decision before building (no STEP 2 built yet).

## Addendum 11 — Funding-spike timing (STEP 2) FAILS the recent-regime gate → REJECT (2026-06-09)

Tested the funding-spike timing overlay (`scripts/funding_timing.py`): harvest the delta-neutral carry
(short perp + long spot) only when annualized trailing funding exceeds a threshold, sit in cash
otherwise; capacity 10, idle slots = cash. Now BASIS-inclusive — index price fetched for 726 symbols
(`scripts/fetch_index_full.py`), hedge P&L = index_return − perp_return. Primary gate = recent regime
(2025-26), per instruction (full sample is inflated by the dead 2021 bull).

**Basis P&L is only ~−0.5%/yr → the index hedge tracks well; delta-neutrality works.** The hedge is
NOT the problem. Timing DOES help in good regimes (full-sample Sharpe: passive 0.83 → timed-20% 1.16
deploying only 38% of capital). But:

**PRIMARY GATE — 2025-26 net (fees+basis), every threshold is NEGATIVE:**

| config | 2025 | 2026 | 25-26 Sharpe |
|---|---|---|---|
| passive | −15.2% | −37.8% | −2.30 |
| timed ann>20% | −8.8% | −21.2% | −1.43 |
| timed ann>40% | −10.8% | −16.9% | −1.46 |
| timed ann>60% | −7.4% | −17.7% | −1.26 |
| timed ann>100% | −2.7% | −19.6% | −0.96 |

Per-year (timed >40%): 2020 +30% / 2021 +39% / 2022 +0% / 2023 +3% / 2024 +11% / **2025 −11% / 2026 −17%**.

**Verdict: REJECT.** The carry is real and large in contango bulls (2020/2021/2024) and timing improves
the good regimes — but it is **net-negative in 2025-26 under every threshold, with negative Sharpe**,
even with basis hedging fine. The trade has been arbitraged away in the current regime; harvesting the
spikes does not rescue it. By the user's explicit rule — "if it's only positive because of 2021, that's
curve-fitting → REJECT" — this fails. No testnet discussion. Funding harvest joins the parked list.

This closes the funding-harvest direction: STEP 1 passive = regime-dependent/decaying; STEP 2 timing =
fails the recent-period gate. The honest cross-strategy finding stands: nothing yet clears a prudent,
recent-regime bar. (Liquidation-cascade timing with real liquidation data remains the one untested
variant, blocked on free historical liquidation feeds.)

## Addendum 12 — Newly-listed perp behavior: a PERSISTENT structural pattern (STEP 0+1) (2026-06-09)

Thesis: institutions structurally can't trade fresh illiquid listings, so inefficiencies persist.
Characterized 713 fresh listings (listed in our window, >=8d data; `scripts/listing_probe.py`).

**Finding — fresh listings systematically bleed after day 1** (from the day-1 close):
mean/median/%neg = −1.3%/−3.2%/63% (+1d), −2.3%/−5.2%/65% (+3d), **−3.4%/−9.4%/67% (+7d)**.
**Per-year fwd7d: −6.5/−1.7/−3.4/−3.3/−0.1/−5.2/−2.2 (2020→2026).** PRESENT EVERY YEAR INCLUDING
2025-26 — it has NOT decayed (opposite of funding). This is the first persistent, recent-regime-intact
pattern the project has found.

Pump→fade magnitude does NOT predict (IC ~0, weakly +); it's a uniform drift-down, not a pump-size
signal. High-pump tercile doesn't fade more. So the tradeable form is "short fresh listings after day1",
not "fade big pumps". Right-skew (median −9.4% vs mean −3.4%) = most fade, a few SQUEEZE hard → squeeze
is the key risk for a naked short; STEP 2 must model stops + aggressive slippage (day-1 |bar ret| ~5.7%,
wide spreads). NOTE: on PERPS a short needs only margin (no borrow) — executable, unlike a spot short —
but new-listing position limits + squeeze risk are real. STEP 1 reported; STEP 2 (tradeable probe) next.

## Addendum 13 — Newly-listed perp SHORT: the project's FIRST gate-pass (STEP 2) (2026-06-09)

Short the day-1 close of each fresh listing, cover after 3 days, +30% squeeze-stop, net of aggressive
slippage + fees, liquidity-filtered (day-1 $vol>$1M), 713 listings (`scripts/listing_strategy.py`).

**Stop tradeoff** (N=3, slip 0.5%/side): naked short max loss −342% (one squeeze) → +30% stop caps it
at **−31%** while mean IMPROVES (+1.2%→+1.4%) and median stays +3.6%. Stops mandatory and effective.

**Per-year net (+30% stop) — POSITIVE EVERY YEAR incl. recent:** 2020 +1.7 / 2021 +3.5 / 2022 +2.0 /
2023 +0.1 / 2024 +0.0 / **2025 +2.3 (median +6.0, n=242) / 2026 +0.5%**. First pattern intact in 2025-26.

**Portfolio:** Sharpe 1.06 full / **2.47 recent** at 0.5% slip (>$5M filter: +2.2% recent). Per-trade
tail bounded −31%. (Portfolio maxDD 99% is an equal-weight-active construction artifact — over-
concentrates when few listings live; proper per-trade sizing fixes it.)

**GATE — PASSED (qualified):** net-positive 2025-26 after slippage+stops+liquidity (✓ +1.9% at 0.5%,
+0.9% at 1.0% slip), Sharpe>0.8 (✓ at 0.5%: 1.06/2.47; FAILS at 1.0% slip: full 0.42), squeeze tail
demonstrably capped (✓ −31%). **The deciding variable is SLIPPAGE** — healthy at 0.5%/side, marginal at
1.0%/side; the per-trade edge is thin (+1.4% mean) so real fill quality on thin listings is make-or-break.

**This is the first genuinely live-relevant, recent-regime-intact, execution-honest edge the project has
found** (after 12 falsifications). It is a small-edge, high-frequency EVENT strategy (100-242 trades/yr,
short perps = margin/no-borrow so shortable). NOT proven live: slippage realism on thin day-1 listings
is unmeasured and decisive. Natural next step: forward paper-trade listing-shorts to record ACTUAL
fills/slippage on real fresh listings (the deciding number). Perp short squeeze risk is real but the
+30% stop bounds it. Cascade-reversal probe still queued.

## Addendum 14 — Listing-short: real slippage MEASURED, edge confirmed (2026-06-09)

The deciding variable (slippage) measured retrospectively on REAL order books (`scripts/listing_slippage.py`),
using data.binance.vision bookDepth (cumulative notional within ±1-5% of mid, ~2-3min snapshots). Walked
the real bid book at day-1-close (short entry = sell) and ask book at cover, 70 recent (2025-26) liquid
listings (>$5M day-1 vol), 93% bookDepth coverage.

**Real VWAP slippage (median):** $10k 0.50%/side, $50k 0.50%/side (mean 0.59%, p90 1.04%), $100k
0.74-0.93%/side. **At $10-50k size, real slippage ≈ 0.5%/side = the backtest assumption.** Net edge holds:
recent-regime ~+2.4%/trade.

**Refinement sweep (`scripts/listing_sweep.py`):** edge is STRONGER on high-volume listings (>$20M day-1)
— the most shortable subset. N=1 highest Sharpe (thin edge, slippage-sensitive), N=7 fattest edge (more
variance); N=3 / >$20M is the robust middle (recent +2.4%, per-trade Sharpe high).

**Gate status:** real slippage ~0.5%/side ✓, forward net tracks backtest ✓, live stop-firing ⏳ (needs
forward). Caveats: displayed-depth (live impact may be modestly worse), p90 tail ~1% on thin names,
capacity-limited (small size). This is the project's strongest validation — the execution variable that
killed every prior lead is measured on real data and CONFIRMS the edge. Next: forward validator
(monitor new listings, log real fills, confirm stops fire) before any small-size live.

## Addendum 15 — Cascade-reversal probe STEP 1: reversion present but regime-dependent (2026-06-10)

Thesis: liquidation cascades = forced-selling overshoots; price mean-reverts after (structural).
Proxy (4h): extreme down bar (<=-8/-12/-15%) + volume spike (>3-5x trailing). Forward returns at
+1/2/4/8 bars, both universes, per-year (`scripts/cascade_probe.py`).

**Reversion CONFIRMED, large, strongest in liquid majors after deep cascades:** ret<=-12%&vol>5x ->
+4-bar mean **+6.5%, 78% hit**; ret<=-15%&vol>5x -> +6.8%, 83%. Peaks ~16h, fades by 32h. Wide 732-set
weaker (+3-4%, 60-65%; illiquid noise, much untradeable). Magnitude >> slippage (~1% RT) so slippage
won't kill it — the falling-knife tail will (needs stops).

**REGIME-DEPENDENT (the caveat):** per-year +4bar (ret<=-12%&vol>3x): majors 2020 -4.7 / 2021 +2.6 /
2022 -1.6 / 2023 +4.1 / 2024 +5.7 / **2025 +10.9 (90% hit) / 2026 +1.8 (n=3, noise)**; wide 2022 **-7.2**
/ 2025 +4.8 / **2026 -1.3 (39% hit, n=548)**. Reversion works in chop/recovery, INVERTS in sustained
bear (2020, 2022, early-2026 wide) — cascades continue, knife keeps falling. 2025 exceptional; 2026
leaning bearish/negative on the wide set.

**Verdict:** reversion is real and tradeable-sized in liquid names, but its recent-regime status is
SPLIT (2025 strong, 2026 weak/negative). STEP 2 must prove net-positive 2025-26 after slippage+stops,
and likely needs a regime filter (sit out sustained downtrends) to handle the bear-continuation risk.
Bigger magnitude but LESS robust across years than the listing-short (which was + every year). Likely
uncorrelated with listing-short (different trigger) -> could combine if both survive. Reported before
STEP 2.

## Addendum 16 — Cascade-reversal STEP 2: regime filter survives 2026, but edge is thin (2026-06-10)

Long the post-cascade bounce (ret<=-12% & vol>3x, liquid $vol>$20M/d, N=4=16h), mandatory stop +
causal regime filter (`scripts/cascade_strategy.py`, 2105 events).

**Naked fails 2026** (full +0.2-0.6%, 2026 -2.5..-3.3%) — bear-continuation as predicted. Stops cap the
tail (-90% naked -> -9% at -8% stop) but don't fix 2026.

**Regime filter — BTC>200d works:** sits out ALL of 2026 (BTC<200d when cascades fired -> 0 trades, no
loss) while preserving 2025 (+3.32%); 25-26 net +3.32%. BTC>50d HURTS (sits out 2025); breadth/DD too
restrictive. Per-year (BTC>200d, stop -8%): 2021 +0.9 / 2023 -0.3 / 2024 +0.9 / 2025 +3.3% (n=563);
2022 & 2026 sat out. **Correlation with listing-short: +0.03 (uncorrelated).**

**Verdict: QUALIFIED but WEAK — NOT a falsification, NOT a strong edge.** The regime filter genuinely
handles the bear-continuation risk (2026 avoided, not lost), 2025 strong, ~uncorrelated with listings.
But: net edge THIN (STEP-1's raw +6% -> +0.2-0.9% net most years on the tradeable universe; only 2025
strong), win rate <50% (positive-skew, fragile, slippage-sensitive), regime-DORMANT (idle in bear),
2025-concentrated. A weak, regime-gated, diversifying CANDIDATE behind the listing-short (the +0.03
correlation is its main virtue) — not a robust standalone edge. The listing-short remains the stronger,
more consistent (+ every year, slippage-measured) edge. No live capital; listing validator untouched.

---

# CURRENT STATE (2026-06-10) — listing-short leads, cascade parked

The research has produced ONE strong edge candidate and one weak backup, after 12 falsifications,
a rejected funding-carry, and a survivorship/execution gauntlet.

## Lead: newly-listed perp SHORT (Addenda 12-14)
Short the day-1 close of fresh USDT-M listings, cover after ~3 days, +30% squeeze stop, liquid subset.
- Recent-regime intact (+ every year incl. 2025 +2.3%, 2026 +0.5%), structural (institutions can't
  trade fresh illiquid listings), shortable (perp = margin, no borrow), squeeze tail capped (-31%).
- Real order-book slippage MEASURED retrospectively ~0.5%/side at $10-50k -> net ~+2.4%/trade.
- **The one deciding unknown: realized slippage on ACTUAL fills** (measured number is displayed-depth;
  live aggressive fills may be worse, p90 tail ~1% on thin names).

## Disciplined path forward (no live capital yet)
1. Listing forward validator is RUNNING (read-only, hourly, baselined 531 perps; `scripts/listing_forward.py`,
   `src/execution/listing_monitor.py`). Accumulate 10-20 real new listings (~weeks). Persists to disk
   (`data_cache/listing_state.json`, `listing_trades.jsonl`), auto-resumes on restart.
2. THE deciding number = realized depth-walk slippage on real listings vs the assumed 0.5%/side, and
   whether forward net edge tracks the backtest +2.4%/trade.
3. IF realized slippage holds near 0.5%/side -> a TINY testnet run to measure ACTUAL order fills (the
   last rung: backtest -> real-book slippage [done] -> forward validator [running] -> testnet fills).
4. Only after the listing-short is live and proven, consider adding the cascade sleeve for diversification.

## Parked: cascade-reversal (Addenda 15-16) — documented backup sleeve
Long the post-cascade bounce, gated on BTC>200d (sits out bear regimes). Weak junior partner: thin net
edge (+0.2-0.9% most years, only 2025 strong, win<50%, regime-dormant). NOT for standalone use. Its sole
value: **+0.03 correlation with the listing-short** -> a second, uncorrelated sleeve to add robustness
ONCE the listing-short is live and proven. No further investment now.

## Status
No live trading. No real capital. Listing validator running (the only active process). Directional,
XS-momentum, XS+stop, and funding-carry strategies all parked/rejected. All findings recorded
(Addenda 1-16). Next checkpoint: review accumulated real listings in ~2 weeks.

## Addendum 17 — Token-unlock probe: STOPPED at STEP 0 (no free data) (2026-06-10)

Thesis: scheduled token unlocks = predictable supply shock institutions can't cheaply arbitrage (same
structural family as the listing-short). STEP 0 data-availability check FIRST (per discipline) — result:
**all free historical unlock-schedule sources are paywalled or app-gated:**
- DefiLlama emissions /emission(s): HTTP 402 "upgrade to paid plan"; defillama.com/unlocks: 403.
- Token Unlocks / Tokenomist: 404/301 (no free public API). CryptoRank vesting: 401. DropsTab: 404.
- CoinGecko free coin endpoint: no unlock/vesting data; circulating-supply-chart endpoint: 401 (paid).

The clever workaround — proxy unlocks via JUMPS in circulating-supply history (no schedule needed) — is
also closed: CoinGecko's supply-history is paid (401) and no free per-token supply-history with depth
exists. **Honest negative on DATA AVAILABILITY, NOT an edge falsification** — the thesis is untested.
No build, no spend (consistent with the no-paid-keys rule). Worth revisiting IF an unlock-data source is
ever purchased (DefiLlama pro ~$300/mo cleanest) — the listing-short success raises the prior that this
structural-supply-shock family has edges. For now: lead with the listing-short alone; cascade parked.

## Addendum 18 — Listing-short TESTNET execution path built (2026-06-10)

Built the last-rung executor so that the moment the validator confirms ~0.5% slippage, we can run the
listing-short on Binance TESTNET for ACTUAL fills. `src/execution/listing_executor.py` + runner
`scripts/listing_testnet.py` + 5 tests (full suite 320 green; validator untouched).

- **Execution:** on a fresh listing's day-1-close trigger (+ liquidity filter), places a real SHORT on
  testnet (perp/margin, no borrow), attaches a +30% STOP_MARKET, covers after the N-day hold or on stop.
  Reuses BinanceClient (testnet URL) + KillSwitch.
- **Measures actual vs assumed:** logs assumed day-1 close vs REAL entry/exit fill, entry/exit slippage,
  net edge vs backtest +2.4%, and whether the +30% stop fires cleanly — the deciding number the
  displayed-depth analysis could only estimate.
- **Safety (hard-guarded):** base_url MUST be the testnet URL (constructing against live raises — unit
  tested); testnet keys are a separate env pair (BINANCE_TESTNET_API_KEY/SECRET); tiny fixed notional
  ($100); low leverage; isolated; own kill switch; config-gated (separate script, default-off);
  separate state/log files (listing_exec_*) so it never disturbs the read-only validator.
- **Runs alongside the validator:** validator logs the displayed-depth ESTIMATE; executor logs the
  ACTUAL fill -> direct estimate-vs-reality comparison.

**Status: built, tested, BLOCKED on testnet keys.** Connectivity check confirms testnet URL selected,
no keys in .env yet. To enable: add BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_API_SECRET (free from
testnet.binancefuture.com) to .env, then dry-run: `python scripts/listing_testnet.py --dry-run BTCUSDT`
(places a tiny short, attaches stop, covers — confirms plumbing) before waiting for a real fresh listing.

## Addendum 19 — TESTNET dry-run SUCCESS: full place/fill/stop/cover validated (2026-06-10)

Ran `python scripts/listing_testnet.py --dry-run BTCUSDT` against Binance Futures TESTNET (real fake-money
account, 5000 USDT). Full execution path works end-to-end:
- **Entry**: market SHORT placed + filled (entry 61,608.7 vs ref close 61,630.6 -> entry slip 0.036% on
  BTC, as expected for a deep-liquidity major).
- **Stop**: testnet REJECTS resting STOP_MARKET via /fapi/v1/order (error -4120, "use Algo Order API").
  Robust fallback -> **poll-managed SOFT stop** (executor checks mark each poll, market-covers on +30%
  breach). Armed correctly at 80,091 (=entry x1.30). Soft stop unit-tested.
- **Cover**: market BUY reduceOnly filled (61,463.7); position confirmed FLAT after settle.
- **Fixes during validation**: (1) qty sizing floored expensive coins below min-notional -> now rounds
  UP to meet minQty/minNotional (BTC 0.0017 = ~$104 > $100 min); (2) dry-run "not flat" was testnet
  position-update LAG, not a real residual (verified flat) -> added settle delay.

Suite 321 green. Listing validator untouched/running. **The last rung's plumbing is proven on testnet**:
orders place, fill, soft-stop arms, cover flattens cleanly, actual-vs-assumed fills logged. NOTE for live:
real Binance may also require Algo API for resting stops; the poll-managed soft stop is endpoint-
independent and is what the bot will use. Ready to run in monitor mode alongside the validator and
execute the real edge on the next fresh listing (logging ACTUAL fills vs the displayed-depth estimate).

## Addendum 20 — Listing-short SURVIVES the spec's adversarial gates (2026-06-10)

Applied cascade_reversal_strategy_spec.md Section-8/9 gates to the LISTING-SHORT (671 liquid fresh
listings, point-in-time, fees + 0.5% slip; `scripts/listing_validation.py`). First strategy to survive.

- **GATE 1 PBO (CSCV, 252 combos): PASS 0.15** (<=0.5). Selection not overfit.
- **GATE 4 CPCV: STRONG** — chosen-config OOS Sharpe across 252 splits: mean +0.122, std 0.046,
  **100% positive**, 5th pct +0.043. Consistent, not path-dependent.
- **GATE 3 Plateau: STRONG** — ALL 36 (N x stop x floor) cells positive, smooth (higher liquidity &
  longer hold -> bigger; only too-tight 5% stop underperforms). Genuine plateau, no spike.
- **GATE 5 Nulls: STRONG** — real +1.21%/trade beats shuffled-timing null (-0.53%, p=0.000) AND
  cost-adjusted random sym+time null (-0.42%, p=0.000). Edge is fresh-listing- AND day-1-timing-specific,
  not illusory.
- **GATE 2 DSR: BORDERLINE** — per-trade SR 0.124 (skew +1.04). DSR=0.966 (12 trials, significant) but
  0.913 (36 trials incl. floor, just under 0.95). Borderline NOT from overfit (PBO 0.15, CPCV 100%) but
  because the per-trade edge is MODEST; strength is breadth (671 trades -> annualized SR ~1.3).

**Verdict: 4/5 gates pass cleanly; DSR borderline-pass.** The adversarial gauntlet CONFIRMED the edge
rather than cracking it — the strongest, most robust result the project has produced. Honest caveat: thin
per-trade edge (SR 0.124) => slippage-sensitive => the testnet/live ACTUAL-FILL validation (running) is
the decisive remaining test; a modest per-trade edge has little room to absorb worse-than-modeled fills.
This strengthens (does not complete) the testnet->live case. Forward processes untouched.

## Addendum 21 — Validation gap caught (swarm audit) + closed (2026-06-11)

A multi-agent code audit (ruflo swarm) flagged a real rigor gap: the Addendum-20 adversarial gates
(PBO/CSCV/DSR/CPCV/nulls in listing_validation.py) used CANON=(N=3, **8% stop**), stop grid [0,5,8,12]%
— but the DEPLOYED live config (listing_executor.py) uses a **+30% stop**. The gauntlet had validated a
different (tighter-stop) variant than the one carrying real money.

CLOSED: re-ran the gauntlet on the actual deployed +30% config. It PASSES, slightly better than the 8%
variant: PBO 0.16, CPCV 100%-positive (5th pct +0.046), plateau 100% cells positive (mean +1.60%),
beats both nulls (p=0.001), per-trade mean +1.585% (vs +1.21% at 8%), skew +0.02 / kurt 2.0 (cleaner,
near-normal vs the 8% config's skew +1.04). DSR unchanged-borderline (0.96 at 12 trials / 0.91 at 36).
listing_validation.py CANON/STOP_GRID updated to the deployed config.

Other audit caveats (valid, mostly already known): (1) live poll-managed soft stop is MORE pessimistic
than the backtest's intrabar stop trigger — a fast intrabar squeeze fills past +30% at the next poll;
(2) 2026 listing sample is thin (~partial year); (3) slippage is displayed-depth, p90 ~1% tail on thin
names; (4) new-listing position limits unmodeled (but our $50 size sidesteps this); (5) CSCV has no
embargo around split boundaries (minor for independent listing events); (6) per-trade SR 0.124 is the
honest unit — the "annualized ~1.3" is concurrency/bar-frequency dependent. Verdict stands: real but
thin edge, deployed config now properly validated, forward fills remain the deciding unknown.

## Addendum 22 — New-strategy ideation (ruflo swarm) + 3 probes: none clears the bar (2026-06-11)

Swarm-ideated new strategies in the structural-inefficiency family (the only kind that survived), then
ran STEP-1 probes on the 3 cheapest (zero new data). Results:
- **Funding-extreme filter** on listing-short: NEGATIVE. IC(day-1 funding, fade) = −0.065; low-funding
  listings short BETTER (+2.75%) than high (+1.37%). Extreme funding doesn't predict a bigger fade. Drop.
- **Delisting bleed** (short into delisting): NEGATIVE. Mean −9% but MEDIAN 0%, only ~30% decline,
  concentrated in the 2022 bear, 2024 flat, n=28. Not systematic, not recent-regime-intact. Drop.
- **Day-3→+7d continuation** (2nd short leg on listings that drifted down through day-3): STEP-1 looked
  alive, so ran full STEP-2 (`scripts/continuation_validation.py`). Per-year 2025-26 +3.77%/58%win (recent
  POSITIVE), PBO 0.31 PASS, plateau 6/6 PASS, drift-filter adds value (real +1.61% vs unconditional
  −0.03%). BUT **DSR 0.819 NOT significant** (per-trade SR 0.068 ≈ half the base's 0.124), CPCV thin
  (+0.069), and it **does NOT beat the shuffled-timing null** (p=0.187 — only the drift-down *selection*
  matters, which the base already exploits). **Verdict: real but too thin → REJECT as standalone.** The
  base listing-short already captures the day-1-3 fade; the extra week is a not-quite-significant trickle.

**Net: no new strategy added.** The base listing-short remains the single edge. This round confirms the
project's core finding — durable edges are scarce; the gauntlet correctly rejected 3 more candidates
(now 16+ falsifications). No src/ changes (327 tests unaffected); analysis only; live bot untouched.
