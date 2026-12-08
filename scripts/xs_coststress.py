"""Cost-stress the deployable XS config (dispersion + per-leg -20% stop).

Re-runs the validated walk-forward at 1x / 1.5x / 2x transaction costs. The base
is 0.09% one-way (0.04% fee + 0.05% slippage). If the edge survives 2x costs it
is robust to fee/slippage assumptions — a key honesty check before live.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.xs_dd as xd  # noqa: E402

BASE = 0.0004 + 0.0005


def main() -> int:
    print("Loading 40-symbol panel + funding ...")
    close, atr, fund = xd.load_all()
    disp = xd.dispersion_scale(close)
    P = close.to_numpy(float)
    F = fund.reindex(columns=close.columns).to_numpy(float)
    idx = close.index
    folds = xd.gen_folds(idx)

    def pos(ts):
        return int(np.searchsorted(idx.values, np.datetime64(ts), "left"))

    grid = [(lb, k) for lb in (12, 42) for k in (3, 5)]
    print(f"{'cost (one-way)':<22}{'PF':>7}{'Sharpe':>8}{'maxDD':>8}{'+folds':>9}{'25-26 PF':>10}{'gap':>7}")
    print("-" * 71)
    for mult in (1.0, 1.5, 2.0):
        xd.COST = BASE * mult
        m = xd.walk_forward(P, F, disp, idx, folds, pos, grid, {"stop": 0.20})
        print(f"{f'{xd.COST*100:.3f}% ({mult:g}x)':<22}{m['pf']:>7.2f}{m['sharpe']:>8.2f}"
              f"{m['dd']:>8.1%}{m['pos']:>5}/{m['folds']:<3}{m['rec_pf']:>10.2f}{m['gap']:>+7.2f}")
    print("\nGATE: Sharpe>0.8, DD<25%, PF>1.2 should hold at 2x for a robust edge.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
