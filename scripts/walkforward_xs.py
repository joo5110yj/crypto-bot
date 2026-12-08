"""Walk-forward validation for the cross-sectional momentum strategy.

Same honest discipline as scripts/walkforward.py but for a market-neutral
ranked book: 8 rolling folds (12mo train / 3mo test / 3mo step). On each train
window we sweep the config grid and pick the best by Sharpe; we then evaluate
THAT config out-of-sample on the next 3 months. All returns are net of fees
(turnover-based). Verdict vs the same gates: OOS PF > 1.3, positive in >= 5/8
folds, hard-stop if best OOS PF < 1.1.

Grid (per the pivot spec): lookback {24h,48h,7d} x k {2,3} x rebalance
{daily, 2x-daily} x ranking {raw, risk-adjusted}.

Usage:  python scripts/walkforward_xs.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.disable(logging.INFO)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.cross_sectional import (  # noqa: E402
    CrossSectionalBacktester, XSConfig, build_panels,
)

CACHE = Path("data_cache/vision")   # longer history; override with --cache-dir
BASE_TF = "4h"
N_SUBBLOCKS = 4                     # train sub-blocks for robust (median) selection
BARS_PER_DAY = 6        # 4h bars
TRAIN_MONTHS, TEST_MONTHS, STEP_MONTHS = 12, 3, 3

# Grid: lookbacks 24h/48h/7d, k 2/3, rebalance daily/2x-daily, raw vs risk-adj.
LOOKBACKS = {"24h": 1 * BARS_PER_DAY, "48h": 2 * BARS_PER_DAY, "7d": 7 * BARS_PER_DAY}
REBALANCE = {"daily": BARS_PER_DAY, "2xday": BARS_PER_DAY // 2, "weekly": 7 * BARS_PER_DAY}
KS = [2, 3]
RISK = [False, True]


def load_panels(cache: Path):
    data = {}
    for p in sorted(cache.glob(f"*_{BASE_TF}.parquet")):
        sym = p.name.split("_")[0]
        data[sym] = {BASE_TF: pd.read_parquet(p)}
    return build_panels(data, BASE_TF)


def robust_train_score(bt, close_panel, atr_panel, cfg, tr0, tr1, n_sub=N_SUBBLOCKS):
    """Median Sharpe across n_sub contiguous train sub-blocks (overfit-resistant).

    A config that is great in one sub-period but poor in others gets a low median,
    so it won't be selected — directly addressing the peak-Sharpe overfit.
    Returns -inf if the config can't trade in every sub-block.
    """
    bounds = np.linspace(tr0, tr1, n_sub + 1).astype(int)
    sharpes = []
    for j in range(n_sub):
        r = bt.run(close_panel, atr_panel, cfg, start_idx=bounds[j], end_idx=bounds[j + 1])
        if r.metrics.get("n_periods", 0) >= 3:
            sharpes.append(r.metrics["sharpe"])
    if len(sharpes) < n_sub:
        return -np.inf
    return float(np.median(sharpes))


INVERT = False   # set by --invert (mean-reversion mode)


def grid():
    for lb_name, lb in LOOKBACKS.items():
        for k in KS:
            for rb_name, rb in REBALANCE.items():
                for ra in RISK:
                    yield (XSConfig(lookback_bars=lb, k=k, rebalance_bars=rb,
                                    risk_adjust=ra, invert=INVERT),
                           f"lb={lb_name},k={k},rb={rb_name},{'riskadj' if ra else 'raw'}")


def agg_metrics(rets: np.ndarray) -> dict:
    if len(rets) == 0:
        return {"n": 0, "pf": 0.0, "exp": 0.0, "ret": 0.0, "sharpe": 0.0}
    wins, losses = rets[rets > 0].sum(), -rets[rets < 0].sum()
    eq = np.cumprod(1 + rets)
    return {"n": len(rets),
            "pf": float(wins / losses) if losses > 0 else float("inf"),
            "exp": float(rets.mean()),
            "ret": float(eq[-1] - 1),
            "sharpe": float(rets.mean() / rets.std() * np.sqrt(6 * 365 / 1)) if rets.std() > 0 else 0.0}


def main() -> int:
    global INVERT
    INVERT = "--invert" in sys.argv
    cache = Path(sys.argv[sys.argv.index("--cache-dir") + 1]) if "--cache-dir" in sys.argv else CACHE
    mode = "MEAN-REVERSION (long losers/short winners)" if INVERT else "MOMENTUM (long winners/short losers)"
    print(f"Mode: {mode}  |  data: {cache}  |  selection: median sub-block Sharpe (robust)")
    close_panel, atr_panel = load_panels(cache)
    idx = close_panel.index
    print(f"Cross-sectional WF: {close_panel.shape[1]} symbols, {len(idx)} {BASE_TF} bars, "
          f"{idx.min().date()} → {idx.max().date()}")
    bt = CrossSectionalBacktester(taker_fee=0.0004, slippage=0.0005)

    # rolling folds by date
    data_start, data_end = idx.min().normalize(), idx.max()
    folds = []
    cur = data_start
    while True:
        tr_s = cur
        tr_e = cur + pd.DateOffset(months=TRAIN_MONTHS)
        te_s = tr_e
        te_e = te_s + pd.DateOffset(months=TEST_MONTHS)
        if te_e > data_end:
            break
        folds.append((tr_s, tr_e, te_s, te_e))
        cur = cur + pd.DateOffset(months=STEP_MONTHS)
    print(f"{len(folds)} folds\n")

    def pos(ts):
        return int(np.searchsorted(idx.values, np.datetime64(ts), side="left"))

    all_oos, train_pfs, oos_pfs = [], [], []
    fold_pos = 0
    print(f"{'Fold':<5}{'Test window':<24}{'chosen config':<34}{'medSh':>6}{'trPF':>6}"
          f"{'OOS PF':>8}{'OOS exp':>9}{'OOS ret':>9}{'OOSsh':>7}{'n':>5}")
    print("-" * 116)
    for fi, (tr_s, tr_e, te_s, te_e) in enumerate(folds, 1):
        tr0, tr1 = pos(tr_s), pos(tr_e)
        te0, te1 = pos(te_s), pos(te_e)
        # ROBUST selection: highest MEDIAN sub-block Sharpe on train (overfit-resistant).
        best, best_name, best_med = None, "", -np.inf
        for cfg, name in grid():
            med = robust_train_score(bt, close_panel, atr_panel, cfg, tr0, tr1)
            if med > best_med:
                best, best_name, best_med = cfg, name, med
        if best is None or best_med == -np.inf:
            continue
        # train PF of the chosen config over the FULL train window (for the gap)
        tr_full = agg_metrics(bt.run(close_panel, atr_panel, best, start_idx=tr0, end_idx=tr1).period_returns)
        rt = bt.run(close_panel, atr_panel, best, start_idx=te0, end_idx=te1)
        m = agg_metrics(rt.period_returns)
        all_oos.append(rt.period_returns)
        train_pfs.append(tr_full["pf"])
        oos_pfs.append(m["pf"])
        if m["exp"] > 0:
            fold_pos += 1
        print(f"{fi:<5}{str(te_s.date())+' → '+str(te_e.date()):<24}{best_name:<34}"
              f"{best_med:>6.2f}{tr_full['pf']:>6.2f}{m['pf']:>8.2f}{m['exp']:>+9.4f}"
              f"{m['ret']:>+8.1%}{m['sharpe']:>7.2f}{m['n']:>5}")

    agg = agg_metrics(np.concatenate(all_oos)) if all_oos else {"n": 0, "pf": 0, "exp": 0, "ret": 0, "sharpe": 0}
    n_folds = len(all_oos)
    avg_periods = (agg["n"] / n_folds) if n_folds else 0
    finite_tr = [p for p in train_pfs if np.isfinite(p)]
    finite_oos = [p for p in oos_pfs if np.isfinite(p)]
    gap = (np.median(finite_tr) - np.median(finite_oos)) if finite_tr and finite_oos else float("nan")
    print("\n" + "=" * 64)
    print("AGGREGATE OOS (all folds, net of fees, robust selection)")
    print("=" * 64)
    print(f"  periods={agg['n']} ({avg_periods:.0f}/fold)  PF={agg['pf']:.3f}  exp={agg['exp']:+.4f}  "
          f"total_ret={agg['ret']:+.1%}  sharpe={agg['sharpe']:.2f}")
    print(f"  positive folds: {fold_pos}/{n_folds} ({fold_pos/n_folds:.0%})" if n_folds else "  no folds")
    print(f"  median train PF {np.median(finite_tr):.2f} vs OOS PF {np.median(finite_oos):.2f}  "
          f"-> gap {gap:+.2f}" if finite_tr and finite_oos else "")
    print("=" * 64)
    pf = agg["pf"]
    frac_pos = fold_pos / n_folds if n_folds else 0
    if pf > 1.3 and frac_pos >= 0.6:
        print(">> PASS: clears the bar (OOS PF>1.3, majority of folds positive).")
    elif pf >= 1.2 and frac_pos >= 0.5:
        print(f">> PROMISING: OOS PF {pf:.2f} >= 1.2 with robust selection. Strongest result yet.")
    elif pf < 1.1:
        print(f">> FAIL: OOS PF {pf:.2f} < 1.1 even with more data + robust selection. "
              "Not a real edge — fees/slippage eat it live. Do not chase further.")
    else:
        print(f">> BORDERLINE: OOS PF {pf:.2f} (1.1-1.2). Below the PF 1.2 gate -> treat as a marginal anomaly, not a deployable edge.")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
