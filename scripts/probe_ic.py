"""Phase A — cheap signal probe: do OI / order-flow features predict returns?

NO TRADING. Pure exploratory Information Coefficient (IC) analysis on 3 years of
12-symbol data. For each candidate feature we report pooled IC at 4h/8h/24h
horizons, per-symbol IC spread, and fold-stability, then apply the HARD GATE:

    If no feature shows |IC| > 0.03 STABLE across folds -> STOP. No signal to
    build on. Report a clean negative and do not proceed to Phase B.

Features are strictly no-lookahead (use only data <= t); forward returns are the
target. Data: data_cache/ml (candles, taker volume) + data_cache/oi (OI,
long/short ratios, taker ratio).

Usage:  python scripts/probe_ic.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.disable(logging.INFO)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml.ic_analysis import gate_check, ic_decay, ic_stability, pooled_ic  # noqa: E402
from src.ml.order_flow import build_order_flow_panel                          # noqa: E402

ML = Path("data_cache/ml")
OI = Path("data_cache/oi")
HORIZONS = [1, 2, 6]        # 4h, 8h, 24h on 4h bars
IC_GATE = 0.03
N_FOLDS = 8


def load():
    syms = sorted(p.name.split("_")[0] for p in OI.glob("*_4h.parquet"))
    close, feats_raw, of = {}, {}, {}
    data = {}
    for s in syms:
        c = pd.read_parquet(ML / f"{s}_4h.parquet").set_index("close_time").sort_index()
        oi = pd.read_parquet(OI / f"{s}_4h.parquet").set_index("close_time").sort_index()
        c.index = pd.to_datetime(c.index, utc=True)
        oi.index = pd.to_datetime(oi.index, utc=True)
        close[s] = c["close"]
        feats_raw[s] = (c, oi)
        data[s] = {"4h": pd.read_parquet(ML / f"{s}_4h.parquet")}
    of = build_order_flow_panel(data, "4h")
    for s in of:
        of[s].index = pd.to_datetime(of[s].index, utc=True)
    return syms, close, feats_raw, of


def build_features(syms, feats_raw, of) -> dict[str, dict[str, pd.Series]]:
    """Return {feature_name: {symbol: series}} — all no-lookahead."""
    F: dict[str, dict[str, pd.Series]] = {}

    def add(name, fn):
        F[name] = {s: fn(s) for s in syms}

    def z(series, w=30):
        return (series - series.rolling(w).mean()) / series.rolling(w).std()

    add("oi_chg_1", lambda s: feats_raw[s][1]["oi"].pct_change(1))
    add("oi_chg_6", lambda s: feats_raw[s][1]["oi"].pct_change(6))
    # OI confirming/diverging the price move: sign(price move) * OI change
    add("oi_price_div", lambda s: np.sign(feats_raw[s][0]["close"].pct_change(1))
        * feats_raw[s][1]["oi"].pct_change(1))
    add("ls_ratio_chg", lambda s: feats_raw[s][1]["ls_ratio"].pct_change(1))
    add("ls_ratio_z", lambda s: z(feats_raw[s][1]["ls_ratio"]))
    add("top_ls_chg", lambda s: feats_raw[s][1]["top_ls_ratio"].pct_change(1))
    add("top_ls_z", lambda s: z(feats_raw[s][1]["top_ls_ratio"]))
    add("taker_ls_ratio", lambda s: feats_raw[s][1]["taker_ls_ratio"])
    add("taker_ls_z", lambda s: z(feats_raw[s][1]["taker_ls_ratio"]))
    add("taker_delta", lambda s: of[s]["taker_delta"])
    add("taker_delta_s3", lambda s: of[s]["taker_delta_smooth3"])
    add("cvd_chg_6", lambda s: of[s]["cvd_change_6"])
    return F


def main() -> int:
    syms, close, feats_raw, of = load()
    span_start = min(c.index.min() for c in close.values())
    span_end = max(c.index.max() for c in close.values())
    print(f"Phase A IC probe: {len(syms)} symbols, {span_start.date()} → {span_end.date()}")
    print(f"Horizons: 4h/8h/24h  |  gate: |IC| > {IC_GATE} stable across {N_FOLDS} folds\n")

    # contiguous fold windows for stability
    edges = pd.date_range(span_start, span_end, periods=N_FOLDS + 1)
    folds = [(edges[i], edges[i + 1]) for i in range(N_FOLDS)]

    F = build_features(syms, feats_raw, of)

    print(f"{'feature':<16}{'IC@4h':>8}{'IC@8h':>8}{'IC@24h':>8}{'fold med|IC|':>13}"
          f"{'signcons':>10}{'GATE':>7}")
    print("-" * 70)
    any_pass = False
    results = {}
    for name, fbysym in F.items():
        dec = ic_decay(fbysym, close, HORIZONS)
        pooled1 = dec.get(1, np.nan)
        fold_ics = ic_stability(fbysym, close, 1, folds)
        gate = gate_check(fold_ics, pooled1, IC_GATE)
        results[name] = (dec, gate)
        passed = gate["passes"]
        any_pass = any_pass or passed
        print(f"{name:<16}{dec.get(1,np.nan):>+8.3f}{dec.get(2,np.nan):>+8.3f}"
              f"{dec.get(6,np.nan):>+8.3f}{gate['median_abs_fold_ic']:>13.3f}"
              f"{gate['sign_consistency']:>10.2f}{'PASS' if passed else 'fail':>7}")

    # best feature by |pooled IC@4h|
    best = max(results, key=lambda k: abs(results[k][0].get(1, 0) or 0))
    best_ic = results[best][0].get(1, np.nan)
    print("\n" + "=" * 70)
    print("PHASE A VERDICT")
    print("=" * 70)
    print(f"  Strongest feature: {best}  pooled IC@4h = {best_ic:+.3f}")
    if any_pass:
        passers = [k for k, (_, g) in results.items() if g["passes"]]
        print(f"  >> SIGNAL FOUND: {passers} clear |IC|>{IC_GATE} stable across folds.")
        print("  >> GO: proceed to Phase B (build features into walk-forward, same gates).")
    else:
        print(f"  >> NO SIGNAL: no feature clears |IC| > {IC_GATE} stable across folds.")
        print("  >> STOP (Phase A hard gate): OI + order-flow on this data has no usable")
        print("     predictive edge. Clean negative — do not build Phase B.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
