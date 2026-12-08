"""Strategy diagnostic deep-dive — quantify WHY nothing holds up OOS.

Four analyses on the cached 6-month / 8-symbol dataset:
  1. Fee/slippage drag — gross (costs off) vs net (costs on) per strategy.
     Answers: is there a real edge being eaten by costs, or no edge at all?
  2. Timeframe sensitivity — each strategy on 15m / 1h / 4h base.
  3. Regime audit — % of the period that was TRENDING / RANGING / CHAOTIC.
  4. Universe — majors (BTC/ETH) vs alts vs all.

Full-6mo backtests are used as a fast screen (in-sample); anything that looks
promising here must still pass walkforward.py before it means anything.

Usage:  python scripts/diagnose.py [--section 1|2|3|4|all]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.disable(logging.INFO)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis import (  # noqa: E402
    funding_contrarian, indicators, signal_generator, volatility_breakout,
)
from src.analysis.backtester import Backtester  # noqa: E402
from src.analysis.regime import detect_regime   # noqa: E402
from src.utils.config import load_config         # noqa: E402

CACHE = Path("data_cache/tune")
TFS = ["4h", "1h", "15m"]

STRATS = {
    "trend":    (signal_generator.generate_signal, {}),
    "funding":  (funding_contrarian.generate_signal,
                 {"fc_funding_threshold": 0.0002, "fc_stop_atr": 1.5, "fc_tp_r": 2.5}),
    "breakout": (volatility_breakout.generate_signal,
                 {"vb_vol_spike": 1.5, "vb_stop_atr": 1.5}),
}


def load_data(symbols):
    data, funding = {}, {}
    for s in symbols:
        data[s] = {tf: pd.read_parquet(CACHE / f"{s}_{tf}.parquet") for tf in TFS}
        fp = CACHE / f"{s}_funding.parquet"
        if fp.exists():
            funding[s] = pd.read_parquet(fp)
    return data, funding


_PRE = None   # {symbol: {tf: indicator_frame}} precomputed once in main()


def bt(base_cfg, overrides, data, funding, tiers, majors, signal_fn, base_tf="1h"):
    cfg = dict(base_cfg); cfg.update(overrides)
    b = Backtester(cfg, tiers=tiers, majors=majors, base_tf=base_tf,
                   use_risk_layer=True, signal_fn=signal_fn, precomputed_ind=_PRE)
    return b.run(data, funding=funding).metrics


def _row(label, m):
    if m.get("n_trades", 0) == 0:
        return f"  {label:<26} n=0"
    return (f"  {label:<26} n={m['n_trades']:<4d} PF={m['profit_factor']:.2f} "
            f"exp={m['expectancy_r']:+.3f}R ret={m['total_return']:+.1%} "
            f"WR={m['win_rate']:.0%} DD={m['max_drawdown']:.0%}")


# --------------------------------------------------------------------------- #
def sec1_costs(base_cfg, data, funding, tiers, majors):
    print("\n" + "=" * 72)
    print("1. FEE/SLIPPAGE DRAG  (gross = costs off, net = costs on)")
    print("=" * 72)
    print("   round-trip modeled cost = 2*taker(0.04%) + 2*slip(0.05%) = 0.18% notional\n")
    for name, (fn, ov) in STRATS.items():
        net = bt(base_cfg, ov, data, funding, tiers, majors, fn)
        gross_cfg = dict(ov); gross_cfg.update(taker_fee=0.0, slippage_pct=0.0)
        gross = bt(base_cfg, gross_cfg, data, funding, tiers, majors, fn)
        print(f"  [{name}]")
        print(_row("gross (no costs)", gross))
        print(_row("net  (with costs)", net))
        if net.get("n_trades", 0):
            drag = gross.get("expectancy_r", 0) - net.get("expectancy_r", 0)
            gpf, npf = gross.get("profit_factor", 0), net.get("profit_factor", 0)
            if gpf > 1.0 and npf < 1.0:
                verdict = "COST-BOUND: real gross edge destroyed by fees"
            elif gpf > 1.0:
                verdict = "edge survives costs (gross & net PF>1)"
            else:
                verdict = "NO EDGE even cost-free — not a cost problem"
            print(f"     cost drag = {drag:+.3f}R/trade | gross PF {gpf:.2f} -> net PF {npf:.2f} | {verdict}\n")


def sec2_timeframe(base_cfg, data, funding, tiers, majors):
    print("\n" + "=" * 72)
    print("2. TIMEFRAME SENSITIVITY  (base_tf = 4h / 1h / 15m; BTC/ETH/SOL for speed)")
    print("=" * 72)
    syms = [s for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT") if s in data]
    sub = {s: data[s] for s in syms}
    subf = {s: funding[s] for s in syms if s in funding}
    subt = {s: tiers.get(s, 1) for s in syms}
    for name, (fn, ov) in STRATS.items():
        print(f"  [{name}]")
        for tf in ("4h", "1h"):   # 15m base stepping is too slow + cost-heavy
            o = dict(ov)
            o["breakout_timeframe"] = tf
            o["entry_timeframe"] = tf
            m = bt(base_cfg, o, sub, subf, subt, majors, fn, base_tf=tf)
            print(_row(f"base_tf={tf}", m))
        print()


def sec3_regime(base_cfg, data, symbols):
    print("\n" + "=" * 72)
    print("3. REGIME AUDIT  (% of 1h bars classified TRENDING / RANGING / CHAOTIC)")
    print("=" * 72)
    totals = {"TRENDING": 0, "RANGING": 0, "CHAOTIC": 0}
    for sym in symbols:
        frames = data[sym]
        ind = _PRE[sym]
        ms = {tf: (df["close_time"].astype("int64") // 1_000_000).to_numpy()
              for tf, df in frames.items()}
        counts = {"TRENDING": 0, "RANGING": 0, "CHAOTIC": 0}
        base_ms = ms["1h"]
        for i in range(indicators.MIN_ROWS, len(frames["1h"])):
            t = int(base_ms[i])
            snaps = {}
            ok = True
            for tf in TFS:
                idx = int(np.searchsorted(ms[tf], t, side="right") - 1)
                if idx < 0:
                    ok = False; break
                s = indicators.snapshot_from_row(ind[tf].iloc[idx], t)
                if s is None:
                    ok = False; break
                snaps[tf] = s
            if not ok:
                continue
            reg = detect_regime(snaps, base_cfg).regime.value
            counts[reg] += 1
        tot = sum(counts.values()) or 1
        for k in totals:
            totals[k] += counts[k]
        print(f"  {sym:10s} TREND {counts['TRENDING']/tot:4.0%}  "
              f"RANGE {counts['RANGING']/tot:4.0%}  CHAOS {counts['CHAOTIC']/tot:4.0%}  "
              f"(n={tot})")
    gt = sum(totals.values()) or 1
    print(f"  {'OVERALL':10s} TREND {totals['TRENDING']/gt:4.0%}  "
          f"RANGE {totals['RANGING']/gt:4.0%}  CHAOS {totals['CHAOTIC']/gt:4.0%}")


def sec4_universe(base_cfg, data, funding, tiers, majors):
    print("\n" + "=" * 72)
    print("4. UNIVERSE  (majors BTC/ETH vs alts vs all)")
    print("=" * 72)
    groups = {
        "majors(BTC,ETH)": ["BTCUSDT", "ETHUSDT"],
        "alts(SOL..LINK)": ["SOLUSDT", "XRPUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "BNBUSDT"],
        "all 8": list(data.keys()),
    }
    for name, (fn, ov) in STRATS.items():
        print(f"  [{name}]")
        for gname, syms in groups.items():
            sub = {s: data[s] for s in syms if s in data}
            subf = {s: funding[s] for s in syms if s in funding}
            subt = {s: tiers.get(s, 1) for s in syms}
            m = bt(base_cfg, ov, sub, subf, subt, majors, fn)
            print(_row(gname, m))
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="all")
    args = ap.parse_args()

    cfg = load_config()
    base_cfg = dict(cfg.settings)
    base_cfg["enable_mean_reversion"] = False
    symbols = cfg.symbols
    tiers = {s: cfg.tier_of(s) for s in symbols}
    majors = cfg.majors_for_correlation

    data, funding = load_data(symbols)
    global _PRE
    print("Precomputing indicator frames (once)...", flush=True)
    _PRE = {s: {tf: indicators.indicator_frame(df) for tf, df in frames.items()}
            for s, frames in data.items()}
    sec = args.section

    if sec in ("1", "all"):
        sec1_costs(base_cfg, data, funding, tiers, majors)
    if sec in ("3", "all"):
        sec3_regime(base_cfg, data, symbols)
    if sec in ("4", "all"):
        sec4_universe(base_cfg, data, funding, tiers, majors)
    if sec in ("2", "all"):
        sec2_timeframe(base_cfg, data, funding, tiers, majors)


if __name__ == "__main__":
    main()
