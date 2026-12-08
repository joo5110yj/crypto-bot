"""Survivorship-bias re-test of the deployable XS config.

The validated result used 40 symbols liquid TODAY (survivorship-biased). This
re-runs the SAME walk-forward (dispersion filter + per-leg -20% stop, robust
selection, 21 purged folds) on a 194-symbol universe that INCLUDES delisted/dead
coins (random, performance-unbiased sample). Both runs are NO-FUNDING for an
apples-to-apples comparison (funding wasn't fetched for the expanded set; it was
a small positive contributor, so these are slightly conservative).

If the edge holds on the broader, less cherry-picked universe -> it is not a
survivorship artifact. If it collapses -> the 1.41 was inflated by hindsight.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.xs_dd as xd  # noqa: E402
from src.analysis.cross_sectional import build_panels  # noqa: E402


def load_dir(d: Path) -> pd.DataFrame:
    data = {}
    for p in sorted(d.glob("*_4h.parquet")):
        sym = p.name.split("_")[0]
        data[sym] = {"4h": pd.read_parquet(p)}
    close, _atr = build_panels(data, "4h")
    return close


def run_universe(name: str, close: pd.DataFrame) -> dict:
    disp = xd.dispersion_scale(close)
    P = close.to_numpy(float)
    F = np.zeros_like(P)                 # no funding -> apples-to-apples
    idx = close.index
    folds = xd.gen_folds(idx)

    def pos(ts):
        return int(np.searchsorted(idx.values, np.datetime64(ts), "left"))

    grid = [(lb, k) for lb in (12, 42) for k in (3, 5)]
    m = xd.walk_forward(P, F, disp, idx, folds, pos, grid, {"stop": 0.20})
    m["_name"] = name
    m["_nsym"] = close.shape[1]
    return m


def main() -> int:
    print("Loading universes ...")
    orig = load_dir(Path("data_cache/vision"))
    full = load_dir(Path("data_cache/vision_full"))
    print(f"  original  : {orig.shape[1]} symbols")
    print(f"  expanded  : {full.shape[1]} symbols (incl. delisted/dead)\n")

    print(f"{'universe':<34}{'PF':>7}{'Sharpe':>8}{'maxDD':>8}{'+folds':>9}{'25-26 PF':>10}{'gap':>7}")
    print("-" * 75)
    for name, close in [("original 40 (no funding)", orig),
                        (f"expanded {full.shape[1]} (survivorship-free)", full)]:
        m = run_universe(name, close)
        print(f"{name:<34}{m['pf']:>7.2f}{m['sharpe']:>8.2f}{m['dd']:>8.1%}"
              f"{m['pos']:>5}/{m['folds']:<3}{m['rec_pf']:>10.2f}{m['gap']:>+7.2f}")

    print("\nINTERPRETATION: if the expanded (survivorship-free) Sharpe holds near the")
    print("original, the edge is real. A large drop = the 1.41 was inflated by hindsight.")
    print("NOTE: shorting dead coins may be optimistic (borrow can vanish) — caveat the short leg.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
