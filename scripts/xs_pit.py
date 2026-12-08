"""Definitive point-in-time, survivorship-free re-test of the XS edge.

Resolves the survivorship question before any deployment decision. The tradeable
universe is reconstructed AS OF each rebalance date:
  * LISTED as of t   -> the symbol has enough non-NaN price history at t for the
                        momentum lookback (no symbol enters before it listed;
                        delisted symbols drop out when their price goes NaN). The
                        per-period valid mask (finite mom + finite forward price)
                        enforces this with no look-ahead.
  * LIQUID as of t   -> the symbol is in the top-N by TRAILING dollar volume
                        (rolling mean, shift(1) => strictly past data). This is
                        "liquid at the time", not "liquid today".
No symbol is included because it survived to today. Run on the FULL ~751-symbol
universe (all USDT-M perps that ever traded), full purged walk-forward, robust
selection, net fees + funding (if fetched).

Validated config: dispersion filter + per-leg -20% stop. Compared to the
survivorship-biased 40-symbol numbers (Sharpe 1.41 / PF 2.23 / DD 21.6%).

GATE for "deployable at small size": clean OOS Sharpe > 0.7, PF > 1.3, 25-26 intact.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.xs_dd as xd  # noqa: E402
from scripts.xs_liquidity import eligibility, walk_forward_liq, load_close_and_dollar_vol  # noqa: E402
from src.analysis.cross_sectional import build_funding_panel  # noqa: E402

FULL = Path("data_cache/vision_full")
TRADED_OUT = Path("/tmp/pit_traded.txt")


def load_funding(close: pd.DataFrame) -> np.ndarray:
    """Funding panel aligned to the close index, if *_funding.parquet exist in the
    full-universe dir; else zeros (no-funding = conservative by ~0.1-0.15 Sharpe)."""
    fdata = {}
    for p in FULL.glob("*_funding.parquet"):
        sym = p.name.split("_")[0]
        if sym in close.columns:
            fdata[sym] = pd.read_parquet(p)
    if not fdata:
        return np.zeros((len(close.index), close.shape[1])), 0
    fp = build_funding_panel(fdata, close.index).reindex(columns=close.columns)
    return fp.to_numpy(float), len(fdata)


def dump_traded_candidates(dvol: pd.DataFrame, top_n: int = 50) -> None:
    """Symbols ever in the top-N liquid set -> the funding-fetch shortlist."""
    elig = eligibility(dvol, top_n)
    ever = [dvol.columns[j] for j in range(dvol.shape[1]) if elig[:, j].any()]
    TRADED_OUT.write_text("\n".join(sorted(ever)))
    print(f"  traded-candidate set (ever top-{top_n} liquid): {len(ever)} symbols "
          f"-> {TRADED_OUT}")


def main() -> int:
    print("Loading FULL survivorship-free universe + dollar-volume ...")
    close, dvol = load_close_and_dollar_vol()
    n_sym = close.shape[1]
    F, n_fund = load_funding(close)
    disp = xd.dispersion_scale(close)
    P = close.to_numpy(float)
    idx = close.index
    folds = xd.gen_folds(idx)

    def pos(ts):
        return int(np.searchsorted(idx.values, np.datetime64(ts), "left"))

    grid = [(lb, k) for lb in (12, 42) for k in (3, 5)]
    print(f"  universe: {n_sym} symbols ({idx.min().date()} → {idx.max().date()})")
    print(f"  funding:  {'ON (' + str(n_fund) + ' symbols)' if n_fund else 'OFF (zeros, conservative)'}\n")
    dump_traded_candidates(dvol, 50)

    print(f"\n{'point-in-time universe':<30}{'PF':>7}{'Sharpe':>8}{'maxDD':>8}{'+folds':>9}{'25-26 PF':>10}{'gap':>7}")
    print("-" * 79)
    print(f"{'(biased 40-symbol baseline)':<30}{2.23:>7.2f}{1.41:>8.2f}{0.216:>8.1%}"
          f"{'16/21':>9}{1.88:>10.2f}{-0.32:>+7.2f}")
    print("-" * 79)
    results = {}
    for top_n in (30, 50):
        elig = eligibility(dvol, top_n)
        m = walk_forward_liq(P, F, disp, elig, folds, pos, grid)
        results[top_n] = m
        gate = "PASS" if (m["sharpe"] > 0.7 and m["pf"] > 1.3 and m["rec_pf"] > 1.0) else "FAIL"
        print(f"{f'top-{top_n} liquid (point-in-time)':<30}{m['pf']:>7.2f}{m['sharpe']:>8.2f}"
              f"{m['dd']:>8.1%}{m['pos']:>5}/{m['folds']:<3}{m['rec_pf']:>10.2f}{m['gap']:>+7.2f}  {gate}")

    print("\nGATE (deployable @ small size): Sharpe>0.7, PF>1.3, 25-26 intact (PF>1.0).")
    best = max(results.values(), key=lambda m: m["sharpe"])
    print(f"Best clean Sharpe {best['sharpe']:.2f} vs biased 1.41  "
          f"=> edge {'HOLDS (modest)' if best['sharpe'] > 0.7 else 'COLLAPSES (survivorship)'}.")
    if not n_fund:
        print("NOTE: no-funding. Funding (~+0.1-0.15 Sharpe) pending fetch for the traded shortlist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
