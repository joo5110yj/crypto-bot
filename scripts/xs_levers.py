"""Cross-sectional momentum — lever comparison to push net OOS PF past 1.2.

Revisits the weekly-momentum near-miss (PF 1.13) by testing four levers, each
walk-forward validated on the 5.7yr data_cache/vision panel with overfit-resistant
selection (best MEDIAN sub-block Sharpe, never peak) and net-of-fees accounting:

  1. lower turnover  — monthly rebalance, and buffer-zone hysteresis
  2. maker cost      — post-only fills (~0.04% round-trip) vs taker (~0.18%)
  3. breadth         — 40-symbol universe vs the original 12
  4. weighting       — inverse-ATR (vol-targeted) vs equal weight

Each scenario fixes the levers under test and sweeps only (lookback x k) robustly,
so a row isolates one lever's effect. HARD GATE: net OOS PF > 1.2 with >=60% folds
positive; if the best honest config can't clear it, STOP (no cherry-picking).

Usage:  python scripts/xs_levers.py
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

VISION = Path("data_cache/vision")
NARROW = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
          "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "ATOMUSDT"]
BARS_DAY = 6
WEEKLY, MONTHLY = 7 * BARS_DAY, 30 * BARS_DAY
TRAIN_M, TEST_M, STEP_M = 12, 3, 3


def load_panel(symbols):
    data = {}
    for s in symbols:
        p = VISION / f"{s}_4h.parquet"
        if p.exists():
            data[s] = {"4h": pd.read_parquet(p)}
    return build_panels(data, "4h")


def gen_folds(index):
    start, end = index.min().normalize(), index.max()
    folds, cur = [], start
    while True:
        tr_s = cur; tr_e = cur + pd.DateOffset(months=TRAIN_M)
        te_s = tr_e; te_e = te_s + pd.DateOffset(months=TEST_M)
        if te_e > end:
            break
        folds.append((tr_s, tr_e, te_s, te_e)); cur = cur + pd.DateOffset(months=STEP_M)
    return folds


def agg(rets):
    if len(rets) == 0:
        return dict(n=0, pf=0.0, exp=0.0, ret=0.0)
    w, l = rets[rets > 0].sum(), -rets[rets < 0].sum()
    return dict(n=len(rets), pf=float(w / l) if l > 0 else float("inf"),
                exp=float(rets.mean()), ret=float(np.cumprod(1 + rets)[-1] - 1))


def robust_score(bt, panel, atr, cfg, tr0, tr1, n_sub):
    bounds = np.linspace(tr0, tr1, n_sub + 1).astype(int)
    sh = []
    for j in range(n_sub):
        m = bt.run(panel, atr, cfg, start_idx=bounds[j], end_idx=bounds[j + 1]).metrics
        if m.get("n_periods", 0) >= 3:
            sh.append(m["sharpe"])
    return float(np.median(sh)) if len(sh) == n_sub else -np.inf


def _aggregate_folds(panel, atr, bt, folds, grid, n_sub, pos):
    oos_returns, tr_pfs, oos_pfs, pos_folds, n_folds = [], [], [], 0, 0
    for tr_s, tr_e, te_s, te_e in folds:
        tr0, tr1, te0, te1 = pos(tr_s), pos(tr_e), pos(te_s), pos(te_e)
        best, best_med = None, -np.inf
        for cfg in grid:
            sc = robust_score(bt, panel, atr, cfg, tr0, tr1, n_sub)
            if sc > best_med:
                best, best_med = cfg, sc
        if best is None or best_med == -np.inf:
            continue
        tr_full = agg(bt.run(panel, atr, best, start_idx=tr0, end_idx=tr1).period_returns)
        r = bt.run(panel, atr, best, start_idx=te0, end_idx=te1).period_returns
        m = agg(r)
        oos_returns.append(r); tr_pfs.append(tr_full["pf"]); oos_pfs.append(m["pf"])
        n_folds += 1
        if m["exp"] > 0:
            pos_folds += 1
    if not oos_returns:
        return dict(n=0, pf=0.0, ppf=0, pos=0, folds=0, gap=float("nan"))
    a = agg(np.concatenate(oos_returns))
    ftr = [p for p in tr_pfs if np.isfinite(p)]; foos = [p for p in oos_pfs if np.isfinite(p)]
    gap = (np.median(ftr) - np.median(foos)) if ftr and foos else float("nan")
    return dict(n=a["n"], pf=a["pf"], exp=a["exp"], ret=a["ret"],
                ppf=a["n"] / n_folds, pos=pos_folds, folds=n_folds, gap=gap)


def main() -> int:
    print("Loading panels (vision 5.7yr)...")
    wide = load_panel(sorted(p.name.split("_")[0] for p in VISION.glob("*_4h.parquet")))
    narrow = load_panel(NARROW)
    print(f"  wide: {wide[0].shape[1]} symbols  |  narrow: {narrow[0].shape[1]} symbols")
    print(f"  span: {wide[0].index.min().date()} → {wide[0].index.max().date()}\n")

    # (name, panel, rebalance, buffer, weight, cost_mode, ks)
    W, N = wide, narrow
    scenarios = [
        ("baseline weekly/12 (taker)",      N, WEEKLY,  0, "equal",   "taker", (2, 3)),
        ("+breadth weekly/40 (taker)",      W, WEEKLY,  0, "equal",   "taker", (3, 5)),
        ("+monthly /40 (taker)",            W, MONTHLY, 0, "equal",   "taker", (3, 5)),
        ("+buffer weekly/40 (taker)",       W, WEEKLY,  3, "equal",   "taker", (3, 5)),
        ("+maker weekly/40",                W, WEEKLY,  0, "equal",   "maker", (3, 5)),
        ("+inv_atr weekly/40 (taker)",      W, WEEKLY,  0, "inv_atr", "taker", (3, 5)),
        ("COMBO weekly/40 buf+invatr+maker", W, WEEKLY, 3, "inv_atr", "maker", (3, 5)),
        ("COMBO monthly/40 buf+invatr+maker", W, MONTHLY, 3, "inv_atr", "maker", (3, 5)),
    ]
    print(f"{'scenario':<38}{'OOS PF':>8}{'exp':>9}{'ret':>8}{'ppf':>6}{'+folds':>8}{'gap':>7}")
    print("-" * 92)
    best_pf, best_name = 0.0, ""
    rows = []
    for name, (panel, atr), rb, buf, wt, cm, ks in [(s[0], s[1], *s[2:]) for s in scenarios]:
        r = _aggregate_folds(panel, atr, CrossSectionalBacktester(cost_mode=cm),
                             gen_folds(panel.index),
                             [XSConfig(lb, k, rb, buffer=buf, weight_mode=wt) for lb in (12, 42) for k in ks],
                             4 if rb == WEEKLY else 2,
                             lambda ts, ix=panel.index: int(np.searchsorted(ix.values, np.datetime64(ts), "left")))
        rows.append((name, r))
        flag = " (LOW ppf!)" if r["ppf"] and r["ppf"] < 6 else ""
        print(f"{name:<38}{r['pf']:>8.2f}{r.get('exp',0):>+9.4f}{r.get('ret',0):>+7.1%}"
              f"{r['ppf']:>6.0f}{r['pos']:>4}/{r['folds']:<3}{r['gap']:>+7.2f}{flag}")
        if r["pf"] > best_pf and r["ppf"] >= 6:    # ignore too-sparse (monthly) for "best"
            best_pf, best_name = r["pf"], name

    print("\n" + "=" * 72)
    print("VERDICT (net of fees, robust selection, gate: OOS PF > 1.2 & >=60% folds)")
    print("=" * 72)
    br = dict(rows)[best_name] if best_name else None
    if br and br["pf"] > 1.2 and br["pos"] / br["folds"] >= 0.6:
        print(f">> PASS: '{best_name}' OOS PF {br['pf']:.2f}, {br['pos']}/{br['folds']} folds. Clears 1.2.")
    elif best_name:
        print(f">> BEST (adequate-sample): '{best_name}' OOS PF {best_pf:.2f} "
              f"({br['pos']}/{br['folds']} folds, gap {br['gap']:+.2f}).")
        print(f">> {'FAILS' if best_pf < 1.2 else 'below folds gate'}: cannot clear PF 1.2 with "
              "overfit-resistant selection. Per the rule: STOP, no cherry-picking. Close it.")
    print("  (monthly rows flagged LOW ppf = too few periods/fold to trust per-fold; aggregate only.)")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
