"""XS momentum deployability test: funding-inclusive PF + vol-targeting.

STEP 1: re-run breadth weekly/40 walk-forward WITH 8h perp funding on both legs
        -> true net OOS PF (vs 1.41 without funding).
STEP 2: apply volatility-targeting (20% / 30% annualized) + per-position cap to
        the funding-inclusive strategy -> does it tame the 65% drawdown WITHOUT
        killing the edge? Reports max DD, Sharpe, per-fold OOS, and 2025-26.

The make-or-break: if PF holds (~1.3+) and DD < 25%, Sharpe > 0.8 after risk
control, it's a real deployable edge. If PF collapses when DD is capped, the
"edge" was just unlevered volatility exposure. Analysis only; nothing wired.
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
    CrossSectionalBacktester, XSConfig, build_funding_panel, build_panels,
)
from scripts.xs_levers import gen_folds, agg, robust_score  # noqa: E402

VISION = Path("data_cache/vision")
WEEKLY = 7 * 6


def load_all():
    syms = sorted(p.name.split("_")[0] for p in VISION.glob("*_4h.parquet"))
    data, fdata = {}, {}
    for s in syms:
        data[s] = {"4h": pd.read_parquet(VISION / f"{s}_4h.parquet")}
        fp = VISION / f"{s}_funding.parquet"
        fdata[s] = pd.read_parquet(fp) if fp.exists() else None
    close, atr = build_panels(data, "4h")
    funding = build_funding_panel(fdata, close.index)
    return close, atr, funding


def maxdd(rets):
    eq = np.cumprod(1 + rets)
    peak = np.maximum.accumulate(eq)
    return float(((peak - eq) / peak).max()) if len(eq) else 0.0


def walk_forward(bt, close, atr, funding, grid, folds, pos, vol_cfg=None):
    """Per-fold robust selection; returns stitched OOS returns/times + per-fold list."""
    oos_r, oos_t, per_fold = [], [], []
    for tr_s, tr_e, te_s, te_e in folds:
        tr0, tr1, te0, te1 = pos(tr_s), pos(tr_e), pos(te_s), pos(te_e)
        best, bm = None, -np.inf
        for cfg in grid:
            sc = robust_score(bt, close, atr, cfg, tr0, tr1, 4)
            if sc > bm:
                best, bm = cfg, sc
        if best is None or bm == -np.inf:
            continue
        if vol_cfg:   # apply the risk overlay to the chosen base config
            best = XSConfig(best.lookback_bars, best.k, best.rebalance_bars,
                            **vol_cfg)
        res = bt.run(close, atr, best, start_idx=te0, end_idx=te1, funding_panel=funding)
        per_fold.append((te_s, agg(res.period_returns)))
        oos_r.append(res.period_returns)
        oos_t.append(res.period_times)
    return (np.concatenate(oos_r) if oos_r else np.array([])), per_fold


def main() -> int:
    print("Loading 40-symbol panel + funding ...")
    close, atr, funding = load_all()
    folds = gen_folds(close.index)
    idx = close.index

    def pos(ts):
        return int(np.searchsorted(idx.values, np.datetime64(ts), "left"))

    bt = CrossSectionalBacktester(cost_mode="taker")
    base_grid = [XSConfig(lb, k, WEEKLY) for lb in (12, 42) for k in (3, 5)]

    # ---- STEP 1: funding-inclusive (no vol-target) ----
    oos, pf_list = walk_forward(bt, close, atr, funding, base_grid, folds, pos)
    m = agg(oos)
    pos_folds = sum(1 for _, fm in pf_list if fm["exp"] > 0)
    print("\n" + "=" * 64)
    print("STEP 1 — funding-inclusive OOS (breadth weekly/40, taker)")
    print("=" * 64)
    print(f"  net OOS PF={m['pf']:.2f}  exp={m['exp']:+.4f}  maxDD={maxdd(oos):.1%}  "
          f"+folds={pos_folds}/{len(pf_list)}  n={len(oos)}")
    print(f"  (vs PF 1.41 WITHOUT funding — funding effect: {'helps' if m['pf']>1.41 else 'hurts/neutral'})")

    # ---- STEP 2: vol-targeting (CONTINUOUS, fixed a-priori config 7d/k=3) ----
    # Vol-targeting needs continuous state, so run full-sample with a fixed config
    # (the edge is OOS-validated in STEP 1; this tests the risk OVERLAY). Per-fold
    # positive-rate + 2025-26 give the held-out read.
    print("\n" + "=" * 70)
    print("STEP 2 — vol-targeting + cap, continuous full-sample (config 7d/k=3, funding on)")
    print("=" * 70)
    print(f"{'config':<24}{'PF':>7}{'maxDD':>8}{'Sharpe':>8}{'totRet':>9}{'+folds':>8}{'25-26 PF':>10}")
    print("-" * 74)

    def fold_read(times, rets):
        posf = nf = 0
        for tr_s, tr_e, te_s, te_e in folds:
            mk = (times >= te_s) & (times < te_e)
            if mk.sum() >= 3:
                nf += 1
                posf += 1 if rets[mk].mean() > 0 else 0
        rec = rets[times >= pd.Timestamp("2025-01-01", tz="UTC")]
        return posf, nf, agg(rec)["pf"]

    for label, vt in [("funding-only (no voltgt)", None), ("voltgt=20% cap0.15", 0.20),
                      ("voltgt=30% cap0.15", 0.30)]:
        kw = dict(vol_target=vt, max_leverage=1.5, pos_cap=0.15, vol_est_window=10) if vt else {}
        cfg = XSConfig(42, 3, WEEKLY, **kw)
        res = bt.run(close, atr, cfg, funding_panel=funding)
        rets = res.period_returns
        times = pd.to_datetime(res.period_times, utc=True)
        posf, nf, rec_pf = fold_read(times, rets)
        mm = res.metrics
        print(f"{label:<24}{mm['pf']:>7.2f}{mm['max_drawdown']:>8.1%}{mm['sharpe']:>8.2f}"
              f"{mm['total_return']:>+8.0%}{posf:>4}/{nf:<3}{rec_pf:>10.2f}")

    print("\n" + "=" * 70)
    print("DEPLOYABILITY GATES: STEP1 funding PF>1.2 | STEP2 maxDD<25%, Sharpe>0.8, edge intact 25-26")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
