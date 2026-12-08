"""Cascade-reversal probe STEP 1 — characterization (no strategy yet).

Thesis: liquidation cascades = violent forced-selling overshoots; price mean-reverts
short-term after (structural, exchange-mechanics, resists arbitrage like fresh
listings). Mechanism = mean-reversion (opposite of the momentum/carry we falsified).

Cascade proxy (data we have, 4h): extreme adverse 1-candle move (<= -8/-12/-15%) +
volume spike (> 3-5x trailing avg). After each event, measure forward return at
+1/2/4/8 candles -> is there systematic bounce? Hit rate + mean by horizon, per-year,
on BOTH liquid majors (data_cache/vision, 40) and the wide 732 set. Recent-regime
(2025-26) from the start. Analysis only.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VOLWIN = 20
HORIZONS = (1, 2, 4, 8)


def load_ohlcv(d: Path):
    data = {}
    for p in sorted(d.glob("*_4h.parquet")):
        df = pd.read_parquet(p).sort_values("open_time").reset_index(drop=True)
        if len(df) < VOLWIN + 10:
            continue
        qv = (df["quote_volume"] if "quote_volume" in df else df["volume"] * df["close"]).to_numpy(float)
        data[p.name.split("_")[0]] = dict(
            c=df["close"].to_numpy(float), qv=qv,
            t=pd.to_datetime(df["close_time"].to_numpy(), utc=True))
    return data


def detect(data, thr, volmult, min_dvol=0.0):
    """Return list of (year, {horizon: fwd_return}) for each cascade-down event."""
    events = []
    for d in data.values():
        c, qv, t = d["c"], d["qv"], d["t"]
        n = len(c)
        ret = np.empty(n); ret[0] = 0.0; ret[1:] = c[1:] / c[:-1] - 1.0
        vtrail = pd.Series(qv).rolling(VOLWIN).mean().shift(1).to_numpy()
        for i in range(VOLWIN, n - max(HORIZONS)):
            if (ret[i] <= thr and np.isfinite(vtrail[i]) and vtrail[i] > 0
                    and qv[i] > volmult * vtrail[i] and qv[i] >= min_dvol):
                fwd = {k: c[i + k] / c[i] - 1.0 for k in HORIZONS}
                events.append((t[i].year, fwd))
    return events


def summarize(events, label):
    if not events:
        print(f"  {label}: 0 events"); return
    print(f"  {label}: {len(events)} events")
    print(f"    {'horizon':<10}{'mean fwd':>10}{'median':>9}{'hit%(bounce)':>14}")
    for k in HORIZONS:
        f = np.array([e[1][k] for e in events])
        print(f"    +{k} bars ({k*4}h){'':<1}{f.mean():>+9.2%}{np.median(f):>+8.2%}{(f>0).mean()*100:>12.0f}%")


def per_year(events, k=4):
    by = defaultdict(list)
    for y, fwd in events:
        by[y].append(fwd[k])
    print(f"    per-year (+{k} bars = {k*4}h fwd):  year: mean / hit% / n")
    for y in sorted(by):
        a = np.array(by[y])
        print(f"      {y}: {a.mean():+6.2%} / {(a>0).mean()*100:3.0f}% / {len(a)}")


def main() -> int:
    universes = [("LIQUID MAJORS (vision, 40)", Path("data_cache/vision")),
                 ("WIDE SET (vision_full, 732)", Path("data_cache/vision_full"))]
    for uname, d in universes:
        data = load_ohlcv(d)
        print(f"\n{'='*70}\n{uname} — {len(data)} symbols\n{'='*70}")
        for thr in (-0.08, -0.12, -0.15):
            for vm in (3.0, 5.0):
                ev = detect(data, thr, vm)
                summarize(ev, f"cascade: ret<={thr:.0%} & vol>{vm:g}x")
        print("\n  --- PER-YEAR (cascade ret<=-12% & vol>3x) ---")
        per_year(detect(data, -0.12, 3.0), k=4)

    print("\nREVERSION present if mean fwd > 0, hit% > 50%, and mean fwd > ~1% (to beat")
    print("slippage). Must hold in 2025-26. STEP 2 (tradeable probe) only if so.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
