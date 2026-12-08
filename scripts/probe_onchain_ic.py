"""Phase A on-chain signal probe (free DefiLlama subset) — IC analysis, NO trading.

Tests whether stablecoin-supply change and chain-TVL change predict DAILY forward
returns (1d/3d/7d) for BTC/ETH/SOL. Reuses the audited IC framework. Hard gate:
|IC| > 0.03 stable across folds, else STOP (clean negative).

SCOPE LIMIT (document with any result): exchange net-flow / reserves / whale
transfers are NOT tested here — they are paywalled (CryptoQuant/Glassnode). A
null result falsifies ONLY the stablecoin-supply + TVL hypothesis, not on-chain
signal in general.

Usage:  python scripts/probe_onchain_ic.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.disable(logging.INFO)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml.ic_analysis import gate_check, ic_decay, ic_stability  # noqa: E402

PRICES = Path("data_cache/vision")     # 4h klines -> resample to daily
ONCHAIN = Path("data_cache/onchain/onchain_daily.parquet")
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
HORIZONS = [1, 3, 7]                   # days
IC_GATE = 0.03
N_FOLDS = 8


def daily_close(sym: str) -> pd.Series:
    df = pd.read_parquet(PRICES / f"{sym}_4h.parquet")
    s = df.set_index("close_time")["close"].sort_index()
    s.index = pd.to_datetime(s.index, utc=True)
    d = s.resample("1D").last().dropna()
    d.index = d.index.normalize()
    return d


def main() -> int:
    onchain = pd.read_parquet(ONCHAIN)
    onchain.index = pd.to_datetime(onchain.index, utc=True).normalize()
    close = {s: daily_close(s) for s in SYMBOLS}

    span = (max(min(c.index.min() for c in close.values()), onchain.dropna(how="all").index.min()),
            min(c.index.max() for c in close.values()))
    print(f"On-chain IC probe (free DefiLlama subset): BTC/ETH/SOL daily, "
          f"{span[0].date()} → {span[1].date()}")
    print(f"Horizons: 1d/3d/7d  |  gate: |IC| > {IC_GATE} stable across {N_FOLDS} folds")
    print("SCOPE: stablecoin supply + TVL only; exchange-flow/whale features paywalled (untested).\n")

    oc = onchain
    # candidate features (no-lookahead daily changes)
    market_wide = {
        "usdt_chg_1": oc["usdt_supply"].pct_change(1),
        "usdt_chg_7": oc["usdt_supply"].pct_change(7),
        "usdc_chg_1": oc["usdc_supply"].pct_change(1),
        "usdc_chg_7": oc["usdc_supply"].pct_change(7),
        "total_stbl_chg_1": oc["total_stbl"].pct_change(1),
        "total_stbl_chg_7": oc["total_stbl"].pct_change(7),
    }
    # chain-specific TVL (own chain) for ETH/SOL
    eth_tvl_1, eth_tvl_7 = oc["eth_tvl"].pct_change(1), oc["eth_tvl"].pct_change(7)
    sol_tvl_1, sol_tvl_7 = oc["sol_tvl"].pct_change(1), oc["sol_tvl"].pct_change(7)

    # Align each feature to its symbol's daily price index so feature and forward
    # return share an index (the framework pools by index; mismatched/duplicate
    # indices otherwise break the concat). Reindex is safe — all indices unique.
    features: dict[str, dict[str, pd.Series]] = {}
    for name, s in market_wide.items():
        features[name] = {sym: s.reindex(close[sym].index) for sym in SYMBOLS}
    features["own_tvl_chg_1"] = {"ETHUSDT": eth_tvl_1.reindex(close["ETHUSDT"].index),
                                 "SOLUSDT": sol_tvl_1.reindex(close["SOLUSDT"].index)}
    features["own_tvl_chg_7"] = {"ETHUSDT": eth_tvl_7.reindex(close["ETHUSDT"].index),
                                 "SOLUSDT": sol_tvl_7.reindex(close["SOLUSDT"].index)}

    edges = pd.date_range(span[0], span[1], periods=N_FOLDS + 1)
    folds = [(edges[i], edges[i + 1]) for i in range(N_FOLDS)]

    print(f"{'feature':<18}{'IC@1d':>8}{'IC@3d':>8}{'IC@7d':>8}{'fold med|IC|':>13}"
          f"{'signcons':>10}{'GATE':>7}")
    print("-" * 72)
    any_pass = False
    best, best_ic = None, 0.0
    for name, fbysym in features.items():
        cb = {s: close[s] for s in fbysym}
        dec = ic_decay(fbysym, cb, HORIZONS)
        pooled = dec.get(1, np.nan)
        fold_ics = ic_stability(fbysym, cb, 1, folds)
        gate = gate_check(fold_ics, pooled, IC_GATE)
        any_pass = any_pass or gate["passes"]
        if abs(pooled or 0) > abs(best_ic):
            best, best_ic = name, pooled
        print(f"{name:<18}{dec.get(1,np.nan):>+8.3f}{dec.get(3,np.nan):>+8.3f}"
              f"{dec.get(7,np.nan):>+8.3f}{gate['median_abs_fold_ic']:>13.3f}"
              f"{gate['sign_consistency']:>10.2f}{'PASS' if gate['passes'] else 'fail':>7}")

    print("\n" + "=" * 72)
    print("ON-CHAIN PHASE A VERDICT  (free subset: stablecoin supply + TVL)")
    print("=" * 72)
    print(f"  Strongest feature: {best}  pooled IC@1d = {best_ic:+.3f}")
    if any_pass:
        print("  >> SIGNAL FOUND in the free subset. Discuss building into the strategy framework.")
    else:
        print(f"  >> NO SIGNAL: no free on-chain feature clears |IC| > {IC_GATE} stable across folds.")
        print("  >> STOP. Clean negative for stablecoin-supply + TVL.")
        print("  SCOPE CAVEAT: exchange-flow / reserve / whale features remain UNTESTED (paywalled).")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
