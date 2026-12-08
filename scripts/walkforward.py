"""Walk-forward validation harness for the crypto futures strategy.

Rolling 3-month train / 1-month test across the full 6-month dataset.
For each fold:
  - Train: choose best config from a small grid (adx_threshold x atr_stop_mult)
  - Test: evaluate that chosen config on the next held-out month (OOS)
No lookahead: train windows are strictly before test windows.
Indicator warmup: test dataset includes 200 lead-in bars before test start,
but only trades whose entry_time falls within the test window are counted.

Usage:
    python scripts/walkforward.py
"""
from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import NamedTuple

import pandas as pd

# -- silence per-signal INFO logs before anything else imports the logger --
logging.disable(logging.INFO)
logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis import (                             # noqa: E402
    funding_contrarian, indicators, signal_generator, volatility_breakout,
)
from src.analysis.backtester import Backtester, Trade  # noqa: E402
from src.utils.config import load_config               # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CACHE = Path("data_cache/tune")
TFS = ["4h", "1h", "15m"]
BASE_TF = "1h"
WARMUP_BARS = 200          # minimum lead-in bars so indicators are valid at test start
# Warmup must cover 200 bars of the SLOWEST timeframe used (4h) so 4h indicators
# (EMA-200) are warm at test_start — 200 * 4h = 800h. Using only 200h left the 4h
# frame cold for most of each test window, under-counting 4h-dependent signals.
SLOWEST_TF_HOURS = 4
TRAIN_MONTHS = 3
TEST_MONTHS = 1
STEP_MONTHS = 1


# ---------------------------------------------------------------------------
# Param grid (kept small to avoid overfitting)
# ---------------------------------------------------------------------------
# Per-strategy parameter grids (kept small to avoid overfitting noise).
TREND_GRID = [{"adx_trending_threshold": a, "atr_stop_multiplier": s}
              for a in (25, 30, 35) for s in (1.5, 2.0, 2.5)]
# Thresholds calibrated to the actual (calm) funding regime in the dataset:
# extremes rarely exceed ~0.0002, so we test mild-crowding fades around the tail.
FUNDING_GRID = [{"fc_funding_threshold": f, "fc_stop_atr": st, "fc_tp_r": tp}
                for f in (0.00012, 0.00015, 0.0002) for st in (1.0, 1.5) for tp in (1.5, 2.5)]
BREAKOUT_GRID = [{"vb_vol_spike": v, "vb_stop_atr": s}
                 for v in (1.3, 1.5, 2.0) for s in (1.5, 2.0)]

STRATEGIES = {
    "trend":    (signal_generator.generate_signal, TREND_GRID),
    "funding":  (funding_contrarian.generate_signal, FUNDING_GRID),
    "breakout": (volatility_breakout.generate_signal, BREAKOUT_GRID),
}

GRID = TREND_GRID                     # default referenced by grid_search_train fallback
DEFAULT_OVERRIDES: dict = {}          # baseline = whatever load_config returns


# ---------------------------------------------------------------------------
# Window generation
# ---------------------------------------------------------------------------
class FoldWindow(NamedTuple):
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp      # exclusive
    test_start: pd.Timestamp
    test_end: pd.Timestamp       # exclusive


def generate_folds(data_start: pd.Timestamp, data_end: pd.Timestamp,
                   train_months: int = TRAIN_MONTHS,
                   test_months: int = TEST_MONTHS,
                   step_months: int = STEP_MONTHS) -> list[FoldWindow]:
    """Generate rolling walk-forward fold windows.

    Train window: [train_start, train_end)
    Test window:  [test_start, test_end)  where test_start == train_end
    Advance by step_months each fold.
    Only include folds where the full test window fits within data_end.
    """
    folds = []
    fold_idx = 0
    cur = data_start
    while True:
        train_start = cur
        train_end = cur + pd.DateOffset(months=train_months)
        test_start = train_end
        test_end = test_start + pd.DateOffset(months=test_months)
        if test_end > data_end:
            break
        folds.append(FoldWindow(
            fold=fold_idx + 1,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
        ))
        cur = cur + pd.DateOffset(months=step_months)
        fold_idx += 1
    return folds


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_cached_data(symbols: list[str], cache_dir: Path = CACHE,
                     tfs: list[str] | None = None) -> tuple[dict, dict]:
    """Load timeframes + funding from parquet cache. Skips symbols missing any tf."""
    tfs = tfs or TFS
    data: dict[str, dict[str, pd.DataFrame]] = {}
    funding: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        frames = {}
        ok = True
        for tf in tfs:
            path = cache_dir / f"{sym}_{tf}.parquet"
            if not path.exists():
                print(f"  (skip {sym}: missing {path.name})")
                ok = False
                break
            frames[tf] = pd.read_parquet(path)
        if not ok:
            continue
        data[sym] = frames
        fpath = cache_dir / f"{sym}_funding.parquet"
        if fpath.exists():
            funding[sym] = pd.read_parquet(fpath)
    if not data:
        raise FileNotFoundError(f"No usable data in {cache_dir} for {symbols}")
    return data, funding


# ---------------------------------------------------------------------------
# Slicing helpers
# ---------------------------------------------------------------------------
def slice_window(data: dict, funding: dict,
                 window_start: pd.Timestamp, window_end: pd.Timestamp) -> tuple[dict, dict]:
    """Slice all timeframe DataFrames to [window_start, window_end) by close_time."""
    out: dict[str, dict[str, pd.DataFrame]] = {}
    for sym, frames in data.items():
        sliced = {}
        for tf, df in frames.items():
            mask = (df["close_time"] >= window_start) & (df["close_time"] < window_end)
            sliced[tf] = df[mask].reset_index(drop=True)
        out[sym] = sliced
    # funding: slice by fundingTime (ms) to the window
    start_ms = int(window_start.value // 1_000_000)
    end_ms = int(window_end.value // 1_000_000)
    out_funding: dict[str, pd.DataFrame] = {}
    for sym, fdf in funding.items():
        mask = (fdf["fundingTime"] >= start_ms) & (fdf["fundingTime"] < end_ms)
        out_funding[sym] = fdf[mask].reset_index(drop=True)
    return out, out_funding


def slice_test_with_warmup(data: dict, funding: dict,
                           test_start: pd.Timestamp, test_end: pd.Timestamp,
                           warmup_bars: int = WARMUP_BARS) -> tuple[dict, dict]:
    """Build a test slice that prepends warmup bars before test_start so indicators
    are warmed up by the time test_start is reached.

    Returns data sliced from (test_start - warmup) to test_end.
    The caller then filters trades by entry_time >= test_start.
    """
    # Lead-in must warm the SLOWEST timeframe (4h): warmup_bars * 4h.
    warmup_duration = pd.Timedelta(hours=warmup_bars * SLOWEST_TF_HOURS)
    warmup_start = test_start - warmup_duration
    return slice_window(data, funding, warmup_start, test_end)


# ---------------------------------------------------------------------------
# Trade filtering
# ---------------------------------------------------------------------------
def filter_trades_in_window(trades: list[Trade],
                            test_start: pd.Timestamp,
                            test_end: pd.Timestamp) -> list[Trade]:
    """Keep only trades whose entry_time (ms) falls within [test_start, test_end)."""
    start_ms = int(test_start.value // 1_000_000)
    end_ms = int(test_end.value // 1_000_000)
    return [t for t in trades if start_ms <= t.entry_time < end_ms]


# ---------------------------------------------------------------------------
# Metrics aggregation from a trade list
# ---------------------------------------------------------------------------
def aggregate_metrics(trades: list[Trade], starting_equity: float = 10_000.0) -> dict:
    """Compute strategy metrics from a flat list of trades."""
    if not trades:
        return {"n_trades": 0, "win_rate": 0.0, "expectancy_r": 0.0,
                "profit_factor": 0.0, "total_pnl": 0.0, "total_return": 0.0,
                "max_drawdown": 0.0, "liquidations": 0, "sharpe": 0.0}
    import numpy as np
    rs = [t.r_multiple for t in trades]
    pnls = [t.pnl for t in trades]
    r = __import__("numpy").array(rs)
    wins = r[r > 0]
    losses = r[r <= 0]
    # Reconstruct equity curve from starting equity + cumulative PnL
    equity = starting_equity
    curve = [equity]
    for pnl in pnls:
        equity += pnl
        curve.append(equity)
    eq = __import__("numpy").array(curve)
    peak = __import__("numpy").maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max()) if len(eq) > 0 else 0.0
    total_pnl = sum(pnls)
    return {
        "n_trades": len(trades),
        "win_rate": float(len(wins) / len(r)),
        "avg_win_r": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss_r": float(losses.mean()) if len(losses) else 0.0,
        "expectancy_r": float(r.mean()),
        "profit_factor": (float(wins.sum() / abs(losses.sum()))
                          if losses.sum() != 0 else math.inf),
        "sharpe": float(r.mean() / r.std()) if r.std() > 0 else 0.0,
        "total_pnl": total_pnl,
        "total_return": total_pnl / starting_equity,
        "max_drawdown": max_dd,
        "liquidations": sum(1 for t in trades if t.liquidated),
    }


# ---------------------------------------------------------------------------
# Running a single backtest with config overrides
# ---------------------------------------------------------------------------
def precompute_frames(data: dict) -> dict:
    """Indicator frames per (symbol, tf) — computed once, reused across a grid."""
    return {s: {tf: indicators.indicator_frame(df) for tf, df in frames.items()}
            for s, frames in data.items()}


def run_backtest(overrides: dict, base_cfg: dict, data: dict, funding: dict,
                 tiers: dict, majors: list, signal_fn=None,
                 base_tf: str = BASE_TF, precomputed_ind=None) -> tuple[list[Trade], dict]:
    """Run Backtester with given overrides on the given data slice.
    Returns (trades, metrics).
    """
    cfg = dict(base_cfg)
    cfg.update(overrides)
    bt = Backtester(cfg, tiers=tiers, majors=majors, starting_equity=10_000,
                    base_tf=base_tf, use_risk_layer=True, signal_fn=signal_fn,
                    precomputed_ind=precomputed_ind)
    result = bt.run(data, funding=funding)
    return result.trades, result.metrics


# ---------------------------------------------------------------------------
# Grid search on training data
# ---------------------------------------------------------------------------
def grid_search_train(base_cfg: dict, train_data: dict, train_funding: dict,
                      tiers: dict, majors: list, grid: list[dict] | None = None,
                      signal_fn=None, base_tf: str = BASE_TF) -> tuple[dict, dict, float]:
    """Run grid search over `grid` on train data. Return (best_overrides, best_metrics, best_score).
    Scoring: expectancy_r (primary). Returns first grid entry if none produce trades.
    """
    grid = grid or GRID
    best_overrides = grid[0]
    best_metrics: dict = {}
    best_score = -math.inf
    pre = precompute_frames(train_data)   # reuse across all grid configs

    for overrides in grid:
        _, metrics = run_backtest(overrides, base_cfg, train_data, train_funding,
                                  tiers, majors, signal_fn, base_tf, precomputed_ind=pre)
        n = metrics.get("n_trades", 0)
        if n == 0:
            continue
        score = metrics.get("expectancy_r", -999)
        if score > best_score:
            best_score = score
            best_overrides = overrides
            best_metrics = metrics

    if not best_metrics:
        _, best_metrics = run_backtest(grid[0], base_cfg, train_data, train_funding,
                                       tiers, majors, signal_fn, base_tf, precomputed_ind=pre)
        best_overrides = grid[0]
        best_score = 0.0

    return best_overrides, best_metrics, best_score


# ---------------------------------------------------------------------------
# Main walk-forward loop
# ---------------------------------------------------------------------------
def _cfg_str(ov: dict) -> str:
    """Compact one-line rendering of a config-override dict for display."""
    if not ov:
        return "default"
    return ",".join(f"{k.split('_')[-1] if len(k) > 12 else k}={v}" for k, v in ov.items())


def run_walkforward(strategy: str = "trend", base_tf: str = BASE_TF,
                    symbols: list[str] | None = None, cache_dir: Path = CACHE,
                    tfs: list[str] | None = None,
                    train_months: int = TRAIN_MONTHS, test_months: int = TEST_MONTHS,
                    step_months: int = STEP_MONTHS, extra_cfg: dict | None = None):
    signal_fn, grid = STRATEGIES[strategy]
    tfs = tfs or TFS
    finest_tf = tfs[-1]   # tfs are ordered slow->fast; use the finest for entry/breakout

    cfg_obj = load_config()
    base_cfg = dict(cfg_obj.settings)
    base_cfg["enable_mean_reversion"] = False   # trend pipeline only routes trend anyway
    base_cfg["entry_timeframe"] = finest_tf
    base_cfg["breakout_timeframe"] = finest_tf
    if extra_cfg:
        base_cfg.update(extra_cfg)
    # Symbols: explicit, else discover from the cache dir, else config default.
    if not symbols:
        discovered = sorted({p.name.split("_")[0] for p in cache_dir.glob(f"*_{tfs[0]}.parquet")})
        symbols = discovered or cfg_obj.symbols
    tiers = {s: cfg_obj.tier_of(s) for s in symbols}
    majors = cfg_obj.majors_for_correlation

    print(f"Walk-forward harness [strategy={strategy}, base_tf={base_tf}, tfs={tfs}]: "
          f"{len(symbols)} symbols, train={train_months}mo test={test_months}mo step={step_months}mo")
    print(f"Grid size: {len(grid)} configs\n")

    # Load cached data
    print(f"Loading cached data from {cache_dir}/ ...")
    full_data, full_funding = load_cached_data(symbols, cache_dir, tfs)

    # Determine data span from the first loaded symbol's finest frame.
    ref = full_data[next(iter(full_data))][finest_tf]
    data_start = ref["close_time"].min().normalize()
    data_end = ref["close_time"].max()

    print(f"Data span: {data_start.date()} → {data_end.date()}\n")

    folds = generate_folds(data_start, data_end, train_months, test_months, step_months)
    print(f"Generated {len(folds)} folds.\n")

    # Per-fold results
    fold_results = []

    for fw in folds:
        print(f"{'='*70}")
        print(f"FOLD {fw.fold}: train [{fw.train_start.date()} – {fw.train_end.date()})"
              f"  test [{fw.test_start.date()} – {fw.test_end.date()})")

        # -- Training slice --
        train_data, train_funding = slice_window(
            full_data, full_funding, fw.train_start, fw.train_end)

        print(f"  Grid search on train data ({len(grid)} configs)...", end="", flush=True)
        best_ov, best_train_m, _ = grid_search_train(
            base_cfg, train_data, train_funding, tiers, majors,
            grid=grid, signal_fn=signal_fn, base_tf=base_tf)
        cfg_chosen = _cfg_str(best_ov)
        print(f" done. Best: {cfg_chosen}  "
              f"(train PF={best_train_m.get('profit_factor', 0):.2f}, "
              f"exp={best_train_m.get('expectancy_r', 0):+.3f}R, "
              f"n={best_train_m.get('n_trades', 0)})")

        # -- Test slice (with warmup lead-in) --
        test_data_warm, test_funding_warm = slice_test_with_warmup(
            full_data, full_funding, fw.test_start, fw.test_end)

        pre_test = precompute_frames(test_data_warm)   # reuse for chosen + baseline

        # Chosen config on test
        chosen_trades_raw, _ = run_backtest(best_ov, base_cfg, test_data_warm,
                                            test_funding_warm, tiers, majors, signal_fn,
                                            base_tf, precomputed_ind=pre_test)
        chosen_trades = filter_trades_in_window(chosen_trades_raw, fw.test_start, fw.test_end)
        chosen_test_m = aggregate_metrics(chosen_trades)

        # Baseline on test
        baseline_trades_raw, _ = run_backtest(DEFAULT_OVERRIDES, base_cfg, test_data_warm,
                                              test_funding_warm, tiers, majors, signal_fn,
                                              base_tf, precomputed_ind=pre_test)
        baseline_trades = filter_trades_in_window(baseline_trades_raw, fw.test_start, fw.test_end)
        baseline_test_m = aggregate_metrics(baseline_trades)

        fold_results.append({
            "fold": fw.fold,
            "train_start": fw.train_start, "train_end": fw.train_end,
            "test_start": fw.test_start, "test_end": fw.test_end,
            "chosen_overrides": best_ov,
            "cfg_str": cfg_chosen,
            "train_pf": best_train_m.get("profit_factor", 0),
            "train_exp": best_train_m.get("expectancy_r", 0),
            "train_n": best_train_m.get("n_trades", 0),
            "test_pf": chosen_test_m.get("profit_factor", 0),
            "test_exp": chosen_test_m.get("expectancy_r", 0),
            "test_wr": chosen_test_m.get("win_rate", 0),
            "test_ret": chosen_test_m.get("total_return", 0),
            "test_dd": chosen_test_m.get("max_drawdown", 0),
            "test_liq": chosen_test_m.get("liquidations", 0),
            "test_n": chosen_test_m.get("n_trades", 0),
            "test_trades": chosen_trades,
            "baseline_test_trades": baseline_trades,
            "baseline_test_pf": baseline_test_m.get("profit_factor", 0),
            "baseline_test_exp": baseline_test_m.get("expectancy_r", 0),
            "baseline_test_n": baseline_test_m.get("n_trades", 0),
            "baseline_test_ret": baseline_test_m.get("total_return", 0),
        })

        print(f"  OOS chosen:   n={chosen_test_m['n_trades']:<4d} "
              f"PF={chosen_test_m.get('profit_factor', 0):.2f}  "
              f"exp={chosen_test_m.get('expectancy_r', 0):+.3f}R  "
              f"ret={chosen_test_m.get('total_return', 0):+.1%}  "
              f"WR={chosen_test_m.get('win_rate', 0):.1%}  "
              f"DD={chosen_test_m.get('max_drawdown', 0):.1%}  "
              f"liq={chosen_test_m.get('liquidations', 0)}")
        print(f"  OOS baseline: n={baseline_test_m['n_trades']:<4d} "
              f"PF={baseline_test_m.get('profit_factor', 0):.2f}  "
              f"exp={baseline_test_m.get('expectancy_r', 0):+.3f}R  "
              f"ret={baseline_test_m.get('total_return', 0):+.1%}")

    # ---------------------------------------------------------------------------
    # Summary table
    # ---------------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("WALK-FORWARD PER-FOLD SUMMARY")
    print(f"{'='*70}")
    hdr = (f"{'Fold':<5} {'Test window':<22} {'chosen cfg':<26} {'TrPF':>6} "
           f"{'OOS PF':>7} {'OOS exp':>8} {'OOS ret':>8} {'OOS WR':>7} "
           f"{'BL PF':>6} {'BL exp':>8}")
    print(hdr)
    print("-" * len(hdr))
    for r in fold_results:
        test_w = f"{r['test_start'].date()} to {r['test_end'].date()}"
        print(f"{r['fold']:<5} {test_w:<22} {r['cfg_str']:<26} {r['train_pf']:>6.2f} "
              f"{r['test_pf']:>7.2f} {r['test_exp']:>+8.3f} {r['test_ret']:>+7.1%} "
              f"{r['test_wr']:>6.1%} "
              f"{r['baseline_test_pf']:>6.2f} {r['baseline_test_exp']:>+8.3f}")

    # ---------------------------------------------------------------------------
    # Aggregate OOS across all folds
    # ---------------------------------------------------------------------------
    all_oos_trades = []
    for r in fold_results:
        all_oos_trades.extend(r["test_trades"])

    agg = aggregate_metrics(all_oos_trades)

    # Baseline aggregate (reuse per-fold baseline trades — no redundant re-run)
    all_baseline_trades: list[Trade] = []
    for r in fold_results:
        all_baseline_trades.extend(r["baseline_test_trades"])
    baseline_agg = aggregate_metrics(all_baseline_trades)

    print(f"\n{'='*70}")
    print("AGGREGATE OOS RESULTS (all folds combined)")
    print(f"{'='*70}")

    def _fmt_agg(label, m):
        n = m.get("n_trades", 0)
        if n == 0:
            print(f"  {label:<22}  n=0 — no trades")
            return
        pf = m.get("profit_factor", 0)
        exp = m.get("expectancy_r", 0)
        wr = m.get("win_rate", 0)
        ret = m.get("total_return", 0)
        dd = m.get("max_drawdown", 0)
        liq = m.get("liquidations", 0)
        sh = m.get("sharpe", 0)
        print(f"  {label:<22}  n={n:<4d} "
              f"PF={pf:.3f}  exp={exp:+.4f}R  WR={wr:.1%}  "
              f"ret={ret:+.2%}  DD={dd:.1%}  liq={liq}  sharpe={sh:.2f}")

    _fmt_agg("Walk-forward (chosen)", agg)
    _fmt_agg("Naive baseline", baseline_agg)

    # ---------------------------------------------------------------------------
    # Verdict
    # ---------------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("VERDICT")
    print(f"{'='*70}")
    oos_exp = agg.get("expectancy_r", 0)
    oos_pf = agg.get("profit_factor", 0)
    bl_exp = baseline_agg.get("expectancy_r", 0)
    bl_pf = baseline_agg.get("profit_factor", 0)
    n_pos_folds = sum(1 for r in fold_results if r["test_exp"] > 0)

    print(f"  Positive-expectancy OOS folds: {n_pos_folds}/{len(fold_results)}")
    print(f"  OOS chosen vs baseline:  exp {oos_exp:+.4f}R vs {bl_exp:+.4f}R  "
          f"|  PF {oos_pf:.3f} vs {bl_pf:.3f}")

    if oos_exp > 0 and oos_pf > 1.0:
        verdict = ("HOLDS UP: Aggregate OOS expectancy is POSITIVE (exp "
                   f"{oos_exp:+.4f}R, PF {oos_pf:.3f}). "
                   "Strategy appears to have real edge out-of-sample.")
    elif oos_exp > 0 and oos_pf <= 1.0:
        verdict = ("MARGINAL: OOS expectancy is slightly positive but PF <= 1.0. "
                   "Edge is marginal or within noise.")
    elif oos_exp <= 0 and oos_pf >= 1.0:
        verdict = ("MIXED: PF >= 1.0 but expectancy is zero or negative. "
                   "Check trade size skew. No reliable edge confirmed.")
    else:
        verdict = (f"NO EDGE: Aggregate OOS expectancy is NEGATIVE (exp "
                   f"{oos_exp:+.4f}R, PF {oos_pf:.3f}). "
                   "Strategy does NOT hold up out-of-sample. Do not deploy.")

    grid_helps = "YES" if oos_exp > bl_exp else "NO"
    print(f"  Does grid search help OOS?  {grid_helps} "
          f"(chosen exp={oos_exp:+.4f}R vs baseline exp={bl_exp:+.4f}R)")
    print(f"\n  >> {verdict}")
    print(f"{'='*70}\n")

    return fold_results, agg


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Walk-forward strategy validation")
    ap.add_argument("--strategy", choices=list(STRATEGIES), default="trend")
    ap.add_argument("--base-tf", default="1h", choices=["15m", "1h", "4h"])
    ap.add_argument("--symbols", nargs="*", default=None)
    ap.add_argument("--cache-dir", default=str(CACHE))
    ap.add_argument("--tfs", default=None, help="comma-separated, e.g. 4h,1h")
    ap.add_argument("--train-months", type=int, default=TRAIN_MONTHS)
    ap.add_argument("--test-months", type=int, default=TEST_MONTHS)
    ap.add_argument("--step-months", type=int, default=STEP_MONTHS)
    ap.add_argument("--market-adx", action="store_true", help="market-wide ADX entry filter")
    ap.add_argument("--market-atr", action="store_true", help="market-wide ATR-expansion entry filter")
    ap.add_argument("--market-min-frac", type=float, default=0.5)
    args = ap.parse_args()
    tfs = args.tfs.split(",") if args.tfs else None
    extra = {}
    if args.market_adx:
        extra["market_adx_filter"] = True
    if args.market_atr:
        extra["market_atr_filter"] = True
    extra["market_min_frac"] = args.market_min_frac
    run_walkforward(strategy=args.strategy, base_tf=args.base_tf, symbols=args.symbols,
                    cache_dir=Path(args.cache_dir), tfs=tfs,
                    train_months=args.train_months, test_months=args.test_months,
                    step_months=args.step_months, extra_cfg=extra)
